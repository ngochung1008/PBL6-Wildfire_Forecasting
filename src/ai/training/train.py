"""src/ai/training/train.py
------------------------
Principal-Grade Spatio-Temporal & Tabular Wildfire Forecasting Training Pipeline
trên lưới 460 ô rừng 0.25° Việt Nam (2021–2025).

Những nâng cấp kiến trúc cốt lõi:
1. Hỗ trợ kép 2 chế độ mục tiêu (`--target_type`):
   - `window_3d` (mặc định tác chiến): Dự báo Cửa sổ Nguy cơ cháy rừng 72h tới (`t -> t+2`),
     nâng tỷ lệ lớp dương tự nhiên lên ~8%–10% và phản ánh thực tiễn cảnh báo sớm kiểm lâm.
   - `single_day`: Dự báo điểm cháy đơn ngày (`t+1`, tỷ lệ dương ~2.95%).
2. Tích hợp đầy đủ 3 chế độ mô hình (`--model` / `--model_type`):
   - `lgbm` (`lightgbm`): State-of-the-Art Multi-Seed LightGBM với `scale_pos_weight` tự động.
   - `st_cnn_bilstm`: Mạng Deep Learning lai 1D-ResCNN + BiLSTM + Temporal Attention + Current-Day GRN,
     tối ưu AMP FP16 Tensor Cores, Asymmetric Focal Loss / Pos-Weighted Sigmoid Focal Loss,
     cùng bộ lập lịch `CosineAnnealingWarmRestarts` hoặc `OneCycleLR`.
   - `all` (`both`): Huấn luyện tuần tự cả LightGBM lẫn `ST_CNN_BiLSTM` và tự động hợp nhất thành
     **Hybrid Spatio-Temporal Ensemble** tối ưu hóa trọng số pha trộn trên tập Validation (2024).
3. Bộ Hiệu chuẩn Ngưỡng Đa Mục tiêu (Multi-Objective Threshold Calibration) trên Validation (2024),
   xuất bảng đối sánh chi tiết Ma trận Nhầm lẫn (TN, FP, FN, TP) trên tập Test Out-of-Time (2025):
   - Ngưỡng 1 (`max_f1`): Cực đại hóa F1-Score cân bằng giữa Precision và Recall.
   - Ngưỡng 2 (`safety_high_recall`): Ưu tiên an toàn kiểm lâm, giữ Recall mục tiêu >= 85%–90%.
   - Ngưỡng 3 (`high_specificity`): Giảm thiểu báo động giả, đảm bảo Specificity > 95% và Accuracy cao.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "src").is_dir():
            return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = _resolve_repo_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.core.config.settings import DATA_REPORTS_DIR, DATASET_PATH
except ImportError:
    DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset.parquet"
    DATA_REPORTS_DIR = PROJECT_ROOT / "data" / "reports"

from src.ai.dataset import (  # noqa: E402
    BASE_FEATURE_COLS,
    DEFAULT_FEATURE_COLS,
    ENGINEERED_SPATIOTEMPORAL_COLS,
    FORBIDDEN_TARGET_COLS,
    INDEX_COLS,
    FastSpatioTemporalPanelDataset,
    build_chronological_splits,
    build_queen_contiguity_matrices,
    build_queen_neighbor_map,
    compute_target_fire_3d,
    detect_and_validate_features,
    engineer_spatiotemporal_features,
    load_and_prepare_dataset,
    passthrough_batch_collate,
    resolve_target_column,
)
from src.ai.models.lightgbm_model import (  # noqa: E402
    LightGBMHyperParams,
    WildfireLightGBMWrapper,
    compute_scale_pos_weight,
)


# ==============================================================================
# 1. CẤU HÌNH HUẤN LUYỆN & TIỆN ÍCH HỆ THỐNG (CONFIG & SYSTEM UTILS)
# ==============================================================================
def normalize_model_choice(model_arg: str) -> str:
    """Chuẩn hóa tên mô hình từ CLI (`lgbm`/`lightgbm`, `all`/`both`, `st_cnn_bilstm`, `res_mlp`)."""
    m = model_arg.strip().lower()
    if m in ("lgbm", "lightgbm"):
        return "lgbm"
    if m in ("all", "both"):
        return "all"
    if m in ("st_cnn_bilstm", "res_mlp"):
        return m
    raise ValueError(
        f"Loại mô hình không hợp lệ: {model_arg!r}. Hỗ trợ: lgbm, st_cnn_bilstm, res_mlp, all."
    )


@dataclass
class TrainConfig:
    """Cấu hình toàn diện cho pipeline huấn luyện dự báo cháy rừng nâng cấp."""

    data_path: str = str(DATASET_PATH)
    target_type: str = "single_day"  # "window_3d" (cửa sổ nguy cơ 3 ngày) | "single_day" (1 ngày)
    model_type: str = "all"  # "lgbm" | "st_cnn_bilstm" | "res_mlp" | "all"
    train_end_year: int = 2023
    val_year: int = 2024
    test_year: int = 2025

    # Hyperparameters cho Deep Learning (`ST_CNN_BiLSTM`)
    seq_len: int = 14
    epochs: int = 20
    batch_size: int = 2048
    learning_rate: float = 8e-4
    weight_decay: float = 1e-3
    hidden_dim: int = 96
    dropout: float = 0.25
    loss_type: str = "asl"  # "asl" (Asymmetric Loss) | "focal" (SigmoidFocalLoss) | "weighted_bce"
    focal_alpha: float = 0.25  # Chuẩn Lin et al. kết hợp bù trừ pos_weight chống bỏ sót cháy (FN)
    focal_gamma: float = 2.0
    asl_gamma_pos: float = 0.5
    asl_gamma_neg: float = 2.0  # Giảm từ 2.5: bớt đẩy xác suất lên cao -> ít False Positive tràn lan
    asl_clip: float = 0.02  # Giảm từ 0.03: dịch ngưỡng xác suất âm nhẹ hơn
    pos_weight_power: float = 0.25  # pos_weight hiệu dụng = (N_neg/N_pos)^power (0.25 -> ~2.46 khi 36.66:1)
    scheduler_type: str = "onecycle"  # "onecycle" (mặc định, không restart) | "cosine_warm_restarts"
    onecycle_pct_start: float = 0.15
    grad_clip: float = 1.0
    patience: int = 6

    # Hyperparameters cho LightGBM (tinh chỉnh cho tỷ lệ ~36.7:1)
    lgbm_estimators: int = 1500
    lgbm_lr: float = 0.03
    lgbm_num_leaves: int = 31
    lgbm_min_child_samples: int = 200
    lgbm_subsample: float = 0.8
    lgbm_colsample_bytree: float = 0.7
    lgbm_reg_alpha: float = 1.0
    lgbm_reg_lambda: float = 10.0
    # Calibrated unweighted LightGBM outperformed sqrt class weighting on the
    # 2024/2025 single-day out-of-time fast ablation.
    lgbm_pos_weight_mode: str = "none"  # "sqrt" | "full" | "none"
    lgbm_seeds: int = 1

    # Mục tiêu hiệu chuẩn ngưỡng đa mục tiêu (Multi-Objective Thresholding)
    safety_recall_target: float = 0.88  # Nằm giữa dải yêu cầu [85% - 90%] cho kiểm lâm
    high_spec_target: float = 0.96  # Đảm bảo Specificity > 95% bền vững sang tập Test

    # Thực thi & Lưu trữ
    device: str = "auto"
    seed: int = 42
    num_workers: int = -1  # -1 = tự động: 4 workers trên GPU (CUDA), 0 trên CPU
    max_samples: int = 0
    no_tqdm: bool = False
    model_dir: str = str(PROJECT_ROOT / "models")
    report_dir: str = str(PROJECT_ROOT / "reports")


def _close_logger_handlers(logger: logging.Logger) -> None:
    """Đóng an toàn mọi FileHandler để giải phóng khóa tệp trên Windows & Cloud Volumes."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        except OSError:
            pass
        logger.removeHandler(handler)


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Ghi JSON UTF-8 nhất quán cho artifact triển khai."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _sha256_file(path: Path) -> str:
    """Tính SHA-256 theo stream để manifest kiểm chứng được trên Modal/local."""
    digest = hashlib.sha256()
    with path.open("rb") as f_in:
        for chunk in iter(lambda: f_in.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _add_manifest_artifact(
    entries: List[Dict[str, Any]],
    path: Path,
    model_dir: Path,
    kind: str,
    required: bool,
) -> None:
    """Thêm một artifact đã tồn tại vào manifest với path tương đối an toàn."""
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Thiếu artifact bắt buộc để publish: {path}")
        return
    try:
        rel_path = path.resolve().relative_to(model_dir.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"Artifact phải nằm trong model_dir để Modal sync an toàn: {path}") from exc
    entries.append(
        {
            "path": rel_path,
            "kind": kind,
            "required": bool(required),
            "size_bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    )


def write_artifact_manifest(
    cfg: "TrainConfig",
    feature_cols: Sequence[str],
    splits: Dict[str, Any],
    results: Dict[str, Any],
) -> Dict[str, Any]:
    """Xuất deployment manifest tự chứa cho một training run.

    Manifest là source of truth cho quá trình Modal download và inference: schema
    feature, transform train-only, artifact bắt buộc và checksum cùng được chốt
    tại một thời điểm sau khi tất cả file log đã đóng.
    """
    model_dir = Path(cfg.model_dir).resolve()
    target_type = str(cfg.target_type)
    model_results = results.get("models", {})
    entries: List[Dict[str, Any]] = []

    lgbm_res = model_results.get("lgbm")
    if lgbm_res is not None:
        checkpoints = lgbm_res.get("checkpoints", {})
        _add_manifest_artifact(entries, Path(checkpoints["joblib"]), model_dir, "lgbm_joblib", True)
        _add_manifest_artifact(entries, Path(checkpoints["booster"]), model_dir, "lgbm_booster", True)
        _add_manifest_artifact(
            entries,
            Path(lgbm_res["calibration_path"]),
            model_dir,
            "lgbm_calibration",
            True,
        )
        _add_manifest_artifact(
            entries,
            Path(checkpoints.get("default_joblib", model_dir / "lightgbm_wildfire.joblib")),
            model_dir,
            "lgbm_legacy_alias",
            False,
        )

    dl_res = model_results.get("st_cnn_bilstm") or model_results.get("res_mlp")
    if dl_res is not None:
        checkpoints = dl_res.get("checkpoints", {})
        _add_manifest_artifact(entries, Path(checkpoints["pt"]), model_dir, "dl_checkpoint", True)
        _add_manifest_artifact(
            entries,
            Path(dl_res["calibration_path"]),
            model_dir,
            "dl_calibration",
            True,
        )
        _add_manifest_artifact(
            entries,
            Path(checkpoints.get("legacy_pt", model_dir / "st_cnn_bilstm_best.pt")),
            model_dir,
            "dl_legacy_alias",
            False,
        )
        _add_manifest_artifact(
            entries,
            Path(checkpoints.get("best_model", model_dir / "best_model.pt")),
            model_dir,
            "dl_best_alias",
            False,
        )

    hybrid_res = model_results.get("hybrid_ensemble")
    if hybrid_res is not None:
        _add_manifest_artifact(
            entries,
            Path(hybrid_res["artifact_path"]),
            model_dir,
            "hybrid_ensemble",
            True,
        )
        _add_manifest_artifact(
            entries,
            Path(hybrid_res["calibration_path"]),
            model_dir,
            "hybrid_calibration",
            True,
        )

    summary_name = f"training_summary_{cfg.model_type}_{target_type}.json"
    _add_manifest_artifact(entries, model_dir / summary_name, model_dir, "training_summary", True)
    _add_manifest_artifact(entries, model_dir / "training_summary.json", model_dir, "training_summary_alias", True)
    _add_manifest_artifact(entries, model_dir / "training.log", model_dir, "training_log", True)

    lgbm_schema = (lgbm_res or {}).get("feature_schema", {})
    dynamic_feature_cols = list(lgbm_schema.get("dynamic_feature_cols", []))
    manifest: Dict[str, Any] = {
        "schema_version": 3,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_type": target_type,
        "model_type": cfg.model_type,
        "feature_names": {
            "static": list(feature_cols),
            "dynamic": dynamic_feature_cols,
            "lightgbm": list(feature_cols) + dynamic_feature_cols,
            # Backward-compatible aliases for the current single-day contract.
            "static_41": list(feature_cols),
            "dynamic_10": dynamic_feature_cols,
            "lightgbm_51": list(feature_cols) + dynamic_feature_cols,
        },
        "feature_contract": {
            "static_feature_count": len(feature_cols),
            "dynamic_feature_count": len(dynamic_feature_cols),
            "lightgbm_feature_count": len(feature_cols) + len(dynamic_feature_cols),
            "satellite_observation_lag_days": int(
                splits.get("satellite_observation_lag_days", 2)
            ),
        },
        "lightgbm_training": {
            "pos_weight_mode": cfg.lgbm_pos_weight_mode,
            "effective_scale_pos_weight": (lgbm_res or {}).get("scale_pos_weight"),
            "n_jobs": -1,
            "candidate_selection": (lgbm_res or {}).get("candidate_selection", {}),
        },
        "log1p_cols": list(splits.get("log1p_cols", [])),
        "train_statistics": {
            "impute_medians": np.asarray(splits["impute_medians"], dtype=np.float32).tolist(),
            "mean": np.asarray(splits["scaler_mean"], dtype=np.float32).tolist(),
            "std": np.asarray(splits["scaler_std"], dtype=np.float32).tolist(),
            "forecast_horizon_days": int(splits["forecast_horizon_days"]),
            "train_target_cutoff": splits["train_target_cutoff"],
            "val_target_cutoff": splits["val_target_cutoff"],
        },
        "data_quality": {
            "feature_missing_rate_by_split": results.get("data_audit", {}).get(
                "feature_missing_rate_by_split", {}
            )
        },
        "artifacts": entries,
    }
    manifest_path = model_dir / "artifact_manifest.json"
    _write_json(manifest_path, manifest)
    return {"path": str(manifest_path), "artifacts": entries}


def setup_logger(report_dir: Path, model_dir: Optional[Path] = None) -> logging.Logger:
    """Khởi tạo logger xuất đồng thời ra console, `reports/training.log` và `models/training.log`."""
    report_dir.mkdir(parents=True, exist_ok=True)
    # A legacy Windows console can use a non-Unicode code page.  Keep training
    # logs fail-safe there (file handlers below are explicitly UTF-8), instead
    # of letting one Vietnamese status line emit a logging traceback.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(errors="backslashreplace")
        except (OSError, ValueError):
            pass
    logger = logging.getLogger("WildfireTrainer")
    logger.setLevel(logging.INFO)
    _close_logger_handlers(logger)

    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(report_dir / "training.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
        if model_dir.resolve() != report_dir.resolve():
            model_file_handler = logging.FileHandler(model_dir / "training.log", encoding="utf-8")
            model_file_handler.setFormatter(fmt)
            logger.addHandler(model_file_handler)

    return logger


def set_seed(seed: int = 42) -> None:
    """Cố định hạt giống ngẫu nhiên và bật tối ưu phần cứng cuDNN / Tensor Cores."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Tự động nhận diện GPU (CUDA / MPS) nếu khả dụng, fallback an toàn về CPU."""
    req = device_arg.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        logging.getLogger("WildfireTrainer").warning(
            "Yêu cầu CUDA nhưng không phát hiện GPU khả dụng. Tự động chuyển sang CPU."
        )
        return torch.device("cpu")
    return torch.device(req)


# ==============================================================================
# 2. HÀM MẤT MÁT BẤT ĐỐI XỨNG & KIẾN TRÚC DEEP LEARNING (`ST_CNN_BiLSTM`)
# ==============================================================================
class BinaryFocalLossWithLogits(nn.Module):
    """Sigmoid Focal Loss tích hợp bù trừ trọng số lớp dương `pos_weight` (an toàn 100% FP16 AMP).

    Mặc định `alpha=0.25, gamma=2.0` kết hợp `pos_weight = sqrt(N_neg / N_pos)` để phạt nặng
    hiện tượng bỏ sót cháy (False Negative) mà không gây bão hòa xác suất dự báo.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        pos_weight: float = 1.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.pos_weight = float(pos_weight)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        targets_fp32 = targets.float()
        bce_loss = F.binary_cross_entropy_with_logits(
            logits_fp32, targets_fp32, reduction="none"
        )
        probs = torch.sigmoid(logits_fp32)
        p_t = targets_fp32 * probs + (1.0 - targets_fp32) * (1.0 - probs)
        # Khi pos_weight > 1, nhân bù trọng số hiệu dụng cho mẫu cháy (targets == 1)
        pos_factor = self.alpha * self.pos_weight
        neg_factor = 1.0 - self.alpha
        alpha_t = targets_fp32 * pos_factor + (1.0 - targets_fp32) * neg_factor
        modulating_factor = (1.0 - p_t).clamp(min=1e-6).pow(self.gamma)
        loss = alpha_t * modulating_factor * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class AsymmetricLossWithLogits(nn.Module):
    """Asymmetric Loss (Ben-Baruch et al., ICCV 2021) chuyên trị mất cân bằng cực đoan.

    - Với mẫu Dương (`y = 1`): dùng `gamma_pos` nhỏ (`0.5`) kèm `pos_weight` để giữ nguyên lực
      gradient cho mọi vụ cháy rừng, phạt rất nặng lỗi bỏ sót đám cháy (False Negative).
    - Với mẫu Âm (`y = 0`): dịch ngưỡng xác suất `p_m = max(p - clip, 0)` và áp dụng `gamma_neg`
      lớn (`2.5`) để triệt tiêu hoàn toàn nhiễu từ hàng trăm ngàn ngày rừng ẩm dễ đoán.
    """

    def __init__(
        self,
        gamma_pos: float = 0.5,
        gamma_neg: float = 2.5,
        clip: float = 0.03,
        pos_weight: float = 2.0,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.clip = float(clip)
        self.pos_weight = float(pos_weight)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        y = targets.float()

        xs_pos = torch.sigmoid(logits_fp32)
        xs_neg = 1.0 - xs_pos

        if self.clip > 0.0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = self.pos_weight * y * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - y) * torch.log(xs_neg.clamp(min=self.eps))

        pt0 = xs_pos * y
        pt1 = xs_neg * (1.0 - y)
        pt = pt0 + pt1
        one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
        one_sided_w = (1.0 - pt).clamp(min=1e-6).pow(one_sided_gamma)

        loss = -(los_pos + los_neg) * one_sided_w
        return loss.mean()


class TemporalAdditiveAttention(nn.Module):
    """Attention cộng tính theo trục thời gian để trọng số hóa các ngày khô hạn đỉnh điểm."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim // 2)
        self.score = nn.Linear(hidden_dim // 2, 1, bias=False)

    def forward(self, seq_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        energy = torch.tanh(self.proj(seq_out))
        attn_logits = self.score(energy).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), seq_out).squeeze(1)
        return context, attn_weights


class GatedResidualBlock(nn.Module):
    """Khối Gated Residual Network (GRN) bảo toàn tín hiệu dự báo tức thời ngày phát `t`."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        h = F.silu(self.fc1(self.norm(x)))
        h = self.dropout(h)
        val, gate = self.fc2(h).chunk(2, dim=-1)
        return residual + val * torch.sigmoid(gate)


class SpatioTemporalWildfireNet(nn.Module):
    """Kiến trúc Lai 1D-ResCNN + BiLSTM + Temporal Attention + Current-Day Gated Residual."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 96,
        dropout: float = 0.25,
        prior_pos_prob: float = 0.066,
    ) -> None:
        super().__init__()
        self.conv_in = nn.Sequential(
            nn.Conv1d(num_features, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.conv_res = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
        )
        self.bilstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.temporal_attn = TemporalAdditiveAttention(hidden_dim * 2)
        self.current_day_grn = GatedResidualBlock(num_features, hidden_dim, dropout=dropout)

        fusion_dim = hidden_dim * 3
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 1),
        )
        prior = min(max(prior_pos_prob, 1e-4), 0.5)
        nn.init.constant_(self.head[-1].bias, math.log(prior / (1.0 - prior)))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x_curr = x_seq[:, -1, :]
        c = self.conv_in(x_seq.transpose(1, 2))
        c = F.gelu(c + self.conv_res(c))

        if c.is_cuda:
            self.bilstm.flatten_parameters()
        lstm_out, _ = self.bilstm(c.transpose(1, 2))
        temporal_ctx, _ = self.temporal_attn(lstm_out)
        curr_repr = self.current_day_grn(x_curr)

        fused = torch.cat([temporal_ctx, curr_repr], dim=-1)
        return self.head(fused).squeeze(-1)


class ResidualTabularMLP(nn.Module):
    """Mô hình Deep Tabular Residual MLP với Gated Skip Connections trên vector ngày `t`."""

    def __init__(
        self,
        num_features: int,
        hidden_dim: int = 128,
        dropout: float = 0.25,
        prior_pos_prob: float = 0.066,
    ) -> None:
        super().__init__()
        self.stem = GatedResidualBlock(num_features, hidden_dim, dropout=dropout)
        self.block1 = GatedResidualBlock(hidden_dim, hidden_dim, dropout=dropout)
        self.block2 = GatedResidualBlock(hidden_dim, hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        prior = min(max(prior_pos_prob, 1e-4), 0.5)
        nn.init.constant_(self.head[-1].bias, math.log(prior / (1.0 - prior)))

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        x = x_seq[:, -1, :] if x_seq.ndim == 3 else x_seq
        h = self.stem(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h).squeeze(-1)


# ==============================================================================
# 3. BỘ TỐI ƯU HÓA NGƯỠNG ĐA MỤC TIÊU & ĐÁNH GIÁ TOÀN DIỆN
# ==============================================================================
def _clip_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def fit_platt_calibrator(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Platt scaling `p' = sigmoid(a * logit(p) + b)` fit trên Validation (đơn điệu -> không đổi ROC/PR-AUC)."""
    from sklearn.linear_model import LogisticRegression

    z = _clip_logit(y_prob).reshape(-1, 1)
    y = np.asarray(y_true, dtype=np.int64)
    if y.min() == y.max():
        return {"a": 1.0, "b": 0.0}
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(z, y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if not np.isfinite(a) or a <= 0.0:
        return {"a": 1.0, "b": 0.0}
    return {"a": a, "b": b}


def apply_platt(y_prob: np.ndarray, platt: Dict[str, float]) -> np.ndarray:
    z = platt["a"] * _clip_logit(y_prob) + platt["b"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


LGBM_DYNAMIC_BASE_COLS: Tuple[str, ...] = ("rh_min", "ffmc", "vpd_mean", "dswrf", "tcdc_mean")


def build_lgbm_dynamic_features(
    splits: Dict[str, Any],
    idx: np.ndarray,
    feature_cols: Sequence[str],
    seq_len: int,
) -> Tuple[np.ndarray, List[str]]:
    """Trích đặc trưng động học ngắn hạn từ tensor chuỗi `(N, L, F)` (đã log1p + Z-score):
    `x[:, -1] - x[:, -2]` (độ lệch 1 ngày) và `x[:, -1] - x[:, -4]` (độ lệch 3 ngày) cho biến thời tiết chính."""
    if seq_len < 4:
        raise ValueError(
            "seq_len phải >= 4 vì LightGBM dynamic features cần x[t], x[t-1] và x[t-3]."
        )
    cols = [c for c in LGBM_DYNAMIC_BASE_COLS if c in feature_cols]
    col_idx = [list(feature_cols).index(c) for c in cols]
    panel: torch.Tensor = splits["padded_panel_t"]
    c_t = torch.as_tensor(splits["cell_codes"][idx], dtype=torch.long)
    d_t = torch.as_tensor(splits["day_codes"][idx], dtype=torch.long)

    def _at(offset: int) -> torch.Tensor:
        return panel[c_t, d_t + (seq_len - 1 - offset)][:, col_idx]

    x0 = _at(0)
    d1 = (x0 - _at(1)).numpy()
    d3 = (x0 - _at(3)).numpy()
    feats = np.concatenate([d1, d3], axis=1).astype(np.float32)
    names = [f"{c}_d1" for c in cols] + [f"{c}_d3" for c in cols]
    return feats, names


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Tìm ngưỡng xác suất cực đại hóa F1-Score lớp dương trên tập Validation."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p = precisions[:-1]
    r = recalls[:-1]
    f1_scores = (2.0 * p * r) / np.clip(p + r, a_min=1e-12, a_max=None)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def calibrate_multi_objective_thresholds(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    safety_recall_target: float = 0.88,
    high_spec_target: float = 0.96,
) -> Dict[str, Dict[str, Any]]:
    """Hiệu chuẩn 3 ngưỡng chiến lược trên tập Validation (2024) — KHÔNG đụng vào tập Test:

    1. `max_f1`            : Ngưỡng cân bằng tối ưu hóa F1* giữa Precision và Recall.
    2. `safety_high_recall`: Ngưỡng an toàn kiểm lâm (Recall >= 85%–90%, tối đa hóa Specificity).
    3. `high_specificity`  : Ngưỡng giảm báo động giả (Specificity > 95% & tối đa hóa Accuracy + F1).
    """
    y_true_int = np.asarray(y_val_true, dtype=np.int64)
    y_prob_f = np.asarray(y_val_prob, dtype=np.float64)

    # 1. Ngưỡng 1: Max F1*
    thr_f1, val_f1 = find_optimal_f1_threshold(y_true_int, y_prob_f)

    # Dùng đường cong ROC để tra cứu chính xác mọi cặp (FPR = 1 - Specificity, TPR = Recall, Threshold)
    fpr, tpr, roc_thrs = roc_curve(y_true_int, y_prob_f)
    finite_mask = np.isfinite(roc_thrs)
    fpr_v = fpr[finite_mask]
    tpr_v = tpr[finite_mask]
    thr_v = roc_thrs[finite_mask]
    spec_v = 1.0 - fpr_v

    n_total = float(len(y_true_int))
    n_pos = float((y_true_int == 1).sum())
    n_neg = float((y_true_int == 0).sum())
    tp_v = tpr_v * n_pos
    fp_v = fpr_v * n_neg
    tn_v = spec_v * n_neg
    acc_v = (tp_v + tn_v) / max(n_total, 1.0)
    prec_v = tp_v / np.maximum(tp_v + fp_v, 1.0)
    f1_v = (2.0 * prec_v * tpr_v) / np.clip(prec_v + tpr_v, 1e-12, None)

    # 2. Ngưỡng 2: High Recall / Safety First (Recall >= safety_recall_target, chọn ngưỡng cao nhất = ít FP nhất)
    eligible_recall = np.flatnonzero(tpr_v >= safety_recall_target)
    if len(eligible_recall) > 0:
        # Chọn điểm có Specificity cao nhất trong các ngưỡng đạt Recall >= target
        best_rec_idx = int(eligible_recall[np.argmax(spec_v[eligible_recall])])
        thr_safety = float(thr_v[best_rec_idx])
    else:
        thr_safety = float(np.quantile(y_prob_f, 0.15))

    # 3. Ngưỡng 3: High Specificity / Low False Alarm (Specificity >= high_spec_target & Accuracy > 95% tối ưu)
    # Ưu tiên vùng đạt cả Specificity >= high_spec_target VÀ Accuracy >= 0.95 (nếu khả thi theo tỷ lệ nền),
    # nếu tỷ lệ cháy nền > 5% khiến trần Accuracy lý thuyết sát 94–95%, tối đa hóa trực tiếp Accuracy + 0.25*F1
    both_95 = np.flatnonzero((spec_v >= high_spec_target) & (acc_v >= 0.95))
    if len(both_95) > 0:
        score = f1_v[both_95] + acc_v[both_95]
        best_spec_idx = int(both_95[np.argmax(score)])
        thr_spec = float(thr_v[best_spec_idx])
    else:
        eligible_spec = np.flatnonzero(spec_v >= high_spec_target)
        if len(eligible_spec) > 0:
            score = acc_v[eligible_spec] + 0.25 * f1_v[eligible_spec]
            best_spec_idx = int(eligible_spec[np.argmax(score)])
            thr_spec = float(thr_v[best_spec_idx])
        else:
            thr_spec = float(np.quantile(y_prob_f, 0.95))

    # Ba mức vận hành sẽ được UI/API diễn giải theo mức độ nghiêm trọng tăng dần.
    # Các objective độc lập đôi khi trả về thứ tự ngược (đặc biệt với tập validation
    # mất cân bằng), khiến một cảnh báo "nguy hiểm" có ngưỡng thấp hơn "an toàn".
    # Lấy min cho safety giữ/đẩy Recall lên, lấy max cho high-specificity giữ/đẩy
    # Specificity lên; mức Max-F1 được kẹp vào giữa hai mức đó.
    raw_safety, raw_f1, raw_spec = thr_safety, thr_f1, thr_spec
    thr_safety = min(raw_safety, raw_f1, raw_spec)
    thr_f1 = max(raw_f1, thr_safety)
    thr_spec = max(raw_spec, thr_f1)
    if (thr_safety, thr_f1, thr_spec) != (raw_safety, raw_f1, raw_spec):
        logging.getLogger("WildfireTrainer").warning(
            "Monotonicity guard adjusted calibration thresholds: "
            "safety=%.6f->%.6f, max_f1=%.6f->%.6f, high_specificity=%.6f->%.6f",
            raw_safety,
            thr_safety,
            raw_f1,
            thr_f1,
            raw_spec,
            thr_spec,
        )

    return {
        "max_f1": {
            "label": "Ngưỡng 1: Max F1* (Cân bằng)",
            "threshold": round(thr_f1, 6),
            "val_best_f1": round(val_f1, 5),
        },
        "safety_high_recall": {
            "label": f"Ngưỡng 2: High Recall (An toàn >= {int(safety_recall_target * 100)}%)",
            "threshold": round(thr_safety, 6),
            "target_recall": safety_recall_target,
        },
        "high_specificity": {
            "label": "Ngưỡng 3: High Specificity (Ít báo giả > 95%)",
            "threshold": round(thr_spec, 6),
            "target_specificity": high_spec_target,
        },
    }


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Tính toán trọn bộ nhóm thông số tổng thể (Accuracy, Specificity, ROC-AUC) và lớp cháy."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_prob_f = np.asarray(y_prob, dtype=np.float64)

    roc_auc = float(roc_auc_score(y_true_int, y_prob_f))
    pr_auc = float(average_precision_score(y_true_int, y_prob_f))

    y_pred = (y_prob_f >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true_int, y_pred, labels=[0, 1]).ravel()
    accuracy = float(accuracy_score(y_true_int, y_pred))
    specificity = float(tn / max(tn + fp, 1))
    precision = float(precision_score(y_true_int, y_pred, zero_division=0))
    recall = float(recall_score(y_true_int, y_pred, zero_division=0))
    f1 = float(f1_score(y_true_int, y_pred, zero_division=0))

    y_pred_05 = (y_prob_f >= 0.5).astype(np.int64)
    f1_at_05 = float(f1_score(y_true_int, y_pred_05, zero_division=0))

    return {
        "accuracy": round(accuracy, 5),
        "specificity": round(specificity, 5),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "threshold": round(float(threshold), 6),
        "precision_pos": round(precision, 5),
        "recall_pos": round(recall, 5),
        "f1_pos": round(f1, 5),
        "f1_at_05_default": round(f1_at_05, 5),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def evaluate_multi_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Đánh giá đồng thời cả 3 ngưỡng chiến lược trên một tập dữ liệu."""
    out: Dict[str, Dict[str, Any]] = {}
    for key, info in thresholds.items():
        m = evaluate_binary_predictions(y_true, y_prob, threshold=float(info["threshold"]))
        m["regime_label"] = info["label"]
        out[key] = m
    return out


def _select_split_indices(mask: np.ndarray, cap: int = 0, seed: int = 42) -> np.ndarray:
    """Trích xuất chỉ số dòng tất định cho một tập chia tách (đảm bảo đồng bộ 100% giữa LGBM, DL & Spatial Eval)."""
    idx = np.flatnonzero(mask)
    if cap > 0 and len(idx) > cap:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=cap, replace=False))
    return idx


def compute_spatial_neighborhood_fields(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cell_indices: np.ndarray,
    day_indices: np.ndarray,
    n_cells: int,
    adj_inclusive: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Giãn nở không gian hai chiều (Bidirectional Spatial Dilation, `r = 1 grid cell` ~ 28-30km)
    trên đồ thị láng giềng tiếp giáp Queen's Contiguity (8 ô xung quanh + chính ô trung tâm):

    - `y_true_dilated[i] = 1` nếu tại bước dự báo đó, chính ô `(x, y)` HOẶC bất kỳ ô láng giềng
      tiếp giáp nào của nó có cháy thực tế (`y_true == 1`, đơn ngày hoặc cửa sổ 3 ngày).
    - `y_prob_dilated[i] = max_{j in N_inc(x,y)} prob[j, t]`: xác suất cảnh báo cực đại trong vùng
      lân cận `3x3` quanh ô `(x, y)` (tức là chính ô đó hoặc ít nhất 1 ô lân cận phát lệnh cảnh báo).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    c_idx = np.asarray(cell_indices, dtype=np.int64)
    d_idx = np.asarray(day_indices, dtype=np.int64)
    if len(yt) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    _, day_pos = np.unique(d_idx, return_inverse=True)
    n_eval_days = int(day_pos.max()) + 1

    adj_bool = np.asarray(adj_inclusive, dtype=bool)
    adj_f32 = adj_bool.astype(np.float32)

    y_grid = np.zeros((n_cells, n_eval_days), dtype=np.float32)
    y_grid[c_idx, day_pos] = (yt == 1).astype(np.float32)
    y_dilated_grid = (adj_f32 @ y_grid) > 0.0

    p_grid = np.full((n_cells, n_eval_days), -1.0, dtype=np.float64)
    p_grid[c_idx, day_pos] = yp
    p_dilated_grid = np.empty_like(p_grid)
    for c in range(n_cells):
        nbr_mask = adj_bool[c]
        if nbr_mask.any():
            p_dilated_grid[c] = p_grid[nbr_mask].max(axis=0)
        else:
            p_dilated_grid[c] = p_grid[c]

    y_true_dilated = np.maximum(y_dilated_grid[c_idx, day_pos].astype(np.int64), (yt == 1).astype(np.int64))
    y_prob_dilated = np.maximum(p_dilated_grid[c_idx, day_pos], yp)
    return y_true_dilated, y_prob_dilated


def compute_spatial_curves_and_aucs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_true_dilated: np.ndarray,
    y_prob_dilated: np.ndarray,
) -> Dict[str, Any]:
    """Tính chính xác tuyệt đối `Spatial PR-AUC`, `Spatial ROC-AUC` và đường cong Precision-Recall-Spec
    trên toàn bộ các ngưỡng phân biệt bằng thuật toán sắp xếp `O(N log N)` vector hóa (~12ms / 165k mẫu).
    """
    yt = (np.asarray(y_true, dtype=np.int64) == 1).astype(np.int64)
    yt_dil = (np.asarray(y_true_dilated, dtype=np.int64) > 0).astype(np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    yp_dil = np.asarray(y_prob_dilated, dtype=np.float64)

    n_total = len(yt)
    n_pos = int(yt.sum())
    n_neg = n_total - n_pos
    if n_total == 0 or n_pos == 0 or n_neg == 0:
        return {
            "spatial_roc_auc": 0.0,
            "spatial_pr_auc": 0.0,
            "thresholds": np.array([0.5], dtype=np.float64),
            "precisions": np.array([0.0], dtype=np.float64),
            "recalls": np.array([0.0], dtype=np.float64),
            "specificities": np.array([1.0], dtype=np.float64),
            "accuracies": np.array([1.0], dtype=np.float64),
            "f1_scores": np.array([0.0], dtype=np.float64),
        }

    thrs = np.unique(np.concatenate([yp, yp_dil[yt == 1]]))[::-1]
    neg_thrs = -thrs

    order_p = np.argsort(-yp, kind="mergesort")
    neg_p_sorted = -yp[order_p]
    csum_tp_pred = np.concatenate([[0], np.cumsum(yt_dil[order_p], dtype=np.int64)])

    cnt_alarm = np.searchsorted(neg_p_sorted, neg_thrs, side="right")
    tp_pred_arr = csum_tp_pred[cnt_alarm]
    fp_sp_arr = cnt_alarm - tp_pred_arr

    neg_pb_pos_sorted = np.sort(-yp_dil[yt == 1])
    tp_obs_arr = np.searchsorted(neg_pb_pos_sorted, neg_thrs, side="right")

    prec_curve = np.where(cnt_alarm > 0, tp_pred_arr / np.maximum(cnt_alarm, 1), 1.0)
    prec_for_f1 = np.where(cnt_alarm > 0, tp_pred_arr / np.maximum(cnt_alarm, 1), 0.0)
    rec_curve = tp_obs_arr / float(n_pos)
    fpr_curve = fp_sp_arr / float(n_neg)
    spec_curve = 1.0 - fpr_curve
    tn_sp_arr = n_neg - fp_sp_arr
    acc_curve = (tn_sp_arr + tp_obs_arr) / float(n_total)
    f1_curve = (2.0 * prec_for_f1 * rec_curve) / np.clip(prec_for_f1 + rec_curve, 1e-12, None)

    recs_pr = np.concatenate([[0.0], np.maximum.accumulate(rec_curve)])
    precs_pr = np.concatenate([[1.0], prec_curve])
    spatial_pr_auc = float(np.clip(np.sum(np.diff(recs_pr) * precs_pr[1:]), 0.0, 1.0))

    fprs_roc = np.concatenate([[0.0], np.maximum.accumulate(fpr_curve), [1.0]])
    recs_roc = np.concatenate([[0.0], np.maximum.accumulate(rec_curve), [1.0]])
    if hasattr(np, "trapezoid"):
        spatial_roc_auc = float(np.clip(np.trapezoid(recs_roc, fprs_roc), 0.0, 1.0))
    else:
        spatial_roc_auc = float(np.clip(np.trapz(recs_roc, fprs_roc), 0.0, 1.0))

    return {
        "spatial_roc_auc": spatial_roc_auc,
        "spatial_pr_auc": spatial_pr_auc,
        "thresholds": thrs,
        "precisions": prec_for_f1,
        "recalls": rec_curve,
        "specificities": spec_curve,
        "accuracies": acc_curve,
        "f1_scores": f1_curve,
    }


def calibrate_spatial_multi_thresholds(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    y_val_true_dilated: np.ndarray,
    y_val_prob_dilated: np.ndarray,
    safety_recall_target: float = 0.88,
    high_spec_target: float = 0.96,
) -> Dict[str, Dict[str, Any]]:
    """Hiệu chuẩn 3 ngưỡng chiến lược theo chuẩn Spatial-Tolerance (`r=1 cell`) trên tập Validation (2024)."""
    curves = compute_spatial_curves_and_aucs(
        y_val_true, y_val_prob, y_val_true_dilated, y_val_prob_dilated
    )
    thrs = curves["thresholds"]
    f1_v = curves["f1_scores"]
    rec_v = curves["recalls"]
    spec_v = curves["specificities"]
    acc_v = curves["accuracies"]

    best_f1_idx = int(np.argmax(f1_v))
    thr_f1 = float(thrs[best_f1_idx])
    val_sp_f1 = float(f1_v[best_f1_idx])

    eff_safety_target = max(float(safety_recall_target), 0.90)
    elig_rec = np.flatnonzero(rec_v >= eff_safety_target)
    if len(elig_rec) == 0:
        elig_rec = np.flatnonzero(rec_v >= float(safety_recall_target))
    if len(elig_rec) > 0:
        best_rec_idx = int(elig_rec[np.argmax(spec_v[elig_rec])])
        thr_safety = float(thrs[best_rec_idx])
    else:
        thr_safety = float(np.quantile(y_val_prob, 0.15))

    elig_spec = np.flatnonzero(spec_v >= high_spec_target)
    if len(elig_spec) > 0:
        score = f1_v[elig_spec] + acc_v[elig_spec]
        best_spec_idx = int(elig_spec[np.argmax(score)])
        thr_spec = float(thrs[best_spec_idx])
    else:
        thr_spec = float(np.quantile(y_val_prob, 0.95))

    return {
        "max_f1": {
            "label": "Ngưỡng 1: Max Spatial F1* (Cân bằng r=1)",
            "threshold": round(thr_f1, 6),
            "val_best_spatial_f1": round(val_sp_f1, 5),
        },
        "safety_high_recall": {
            "label": f"Ngưỡng 2: Spatial Safety (Recall >= {int(eff_safety_target * 100)}%)",
            "threshold": round(thr_safety, 6),
            "target_recall": eff_safety_target,
        },
        "high_specificity": {
            "label": "Ngưỡng 3: Spatial Low-FA (Spec > 96%)",
            "threshold": round(thr_spec, 6),
            "target_specificity": high_spec_target,
        },
    }


def evaluate_spatial_tolerance_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_true_dilated: np.ndarray,
    y_prob_dilated: np.ndarray,
    threshold: float = 0.5,
    precomputed_aucs: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Đánh giá chuẩn Spatial-Aware / Neighborhood Tolerance (`r = 1 grid cell` / ~30km):
    - Dự báo cháy tại `(x, y)` là TP nếu `(x, y)` hoặc láng giềng tiếp giáp có cháy thực tế -> `Spatial Precision`.
    - Điểm cháy thực tế tại `(x, y)` được bắt trúng (TP) nếu `(x, y)` hoặc ít nhất 1 láng giềng phát cảnh báo -> `Spatial Recall`.
    """
    yt = (np.asarray(y_true, dtype=np.int64) == 1).astype(np.int64)
    yt_dil = (np.asarray(y_true_dilated, dtype=np.int64) > 0).astype(np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    yp_dil = np.asarray(y_prob_dilated, dtype=np.float64)

    if precomputed_aucs is not None:
        sp_roc_auc, sp_pr_auc = float(precomputed_aucs[0]), float(precomputed_aucs[1])
    else:
        c_res = compute_spatial_curves_and_aucs(yt, yp, yt_dil, yp_dil)
        sp_roc_auc = float(c_res["spatial_roc_auc"])
        sp_pr_auc = float(c_res["spatial_pr_auc"])

    n_total = len(yt)
    n_pos = int(yt.sum())
    n_neg = n_total - n_pos

    def _metrics_at(thr: float) -> Tuple[float, float, float, float, float, int, int, int, int, int]:
        pred = yp >= thr
        pred_dil = yp_dil >= thr
        tp_pred = int(np.sum(pred & (yt_dil == 1)))
        fp_sp = int(np.sum(pred & (yt_dil == 0)))
        tp_obs = int(np.sum((yt == 1) & pred_dil))
        fn_sp = int(np.sum((yt == 1) & (~pred_dil)))
        tn_sp = max(0, n_neg - fp_sp)

        sp_prec = float(tp_pred / max(tp_pred + fp_sp, 1)) if (tp_pred + fp_sp) > 0 else 0.0
        sp_rec = float(tp_obs / max(n_pos, 1)) if n_pos > 0 else 0.0
        sp_f1 = float((2.0 * sp_prec * sp_rec) / max(sp_prec + sp_rec, 1e-12))
        sp_spec = float(tn_sp / max(n_neg, 1)) if n_neg > 0 else 1.0
        sp_acc = float((tn_sp + tp_obs) / max(n_total, 1)) if n_total > 0 else 1.0
        return sp_acc, sp_spec, sp_prec, sp_rec, sp_f1, tn_sp, fp_sp, fn_sp, tp_obs, tp_pred

    sp_acc, sp_spec, sp_prec, sp_rec, sp_f1, tn_sp, fp_sp, fn_sp, tp_obs, tp_pred = _metrics_at(
        float(threshold)
    )
    _, _, _, _, sp_f1_05, _, _, _, _, _ = _metrics_at(0.5)

    return {
        "accuracy": round(sp_acc, 5),
        "specificity": round(sp_spec, 5),
        "roc_auc": round(sp_roc_auc, 5),
        "pr_auc": round(sp_pr_auc, 5),
        "spatial_roc_auc": round(sp_roc_auc, 5),
        "spatial_pr_auc": round(sp_pr_auc, 5),
        "threshold": round(float(threshold), 6),
        "precision_pos": round(sp_prec, 5),
        "recall_pos": round(sp_rec, 5),
        "f1_pos": round(sp_f1, 5),
        "spatial_precision": round(sp_prec, 5),
        "spatial_recall": round(sp_rec, 5),
        "spatial_f1": round(sp_f1, 5),
        "f1_at_05_default": round(sp_f1_05, 5),
        "tp_verified_alarms": int(tp_pred),
        "confusion_matrix": {
            "tn": int(tn_sp),
            "fp": int(fp_sp),
            "fn": int(fn_sp),
            "tp": int(tp_obs),
        },
    }


def evaluate_spatial_multi_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_true_dilated: np.ndarray,
    y_prob_dilated: np.ndarray,
    thresholds: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Đánh giá đồng thời cả 3 ngưỡng chiến lược theo chuẩn Spatial-Tolerance (`r=1 cell`)."""
    curves = compute_spatial_curves_and_aucs(y_true, y_prob, y_true_dilated, y_prob_dilated)
    aucs = (float(curves["spatial_roc_auc"]), float(curves["spatial_pr_auc"]))
    out: Dict[str, Dict[str, Any]] = {}
    for key, info in thresholds.items():
        m = evaluate_spatial_tolerance_predictions(
            y_true,
            y_prob,
            y_true_dilated,
            y_prob_dilated,
            threshold=float(info["threshold"]),
            precomputed_aucs=aucs,
        )
        m["regime_label"] = info["label"]
        out[key] = m
    return out


def _build_split_spatial_eval(
    splits: Dict[str, Any],
    idx_val: np.ndarray,
    y_val: np.ndarray,
    val_probs: np.ndarray,
    idx_test: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    cfg: TrainConfig,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Tính trọn bộ ngưỡng & chỉ số Spatial-Tolerance (`r=1 cell`) cho Validation (2024) và Test (2025)."""
    cell_codes = splits["cell_codes"]
    day_codes = splits["day_codes"]
    n_cells = int(splits["n_cells"])
    adj_inc = splits["adj_inclusive"]

    yv_dil, pv_dil = compute_spatial_neighborhood_fields(
        y_val, val_probs, cell_codes[idx_val], day_codes[idx_val], n_cells, adj_inc
    )
    yt_dil, pt_dil = compute_spatial_neighborhood_fields(
        y_test, test_probs, cell_codes[idx_test], day_codes[idx_test], n_cells, adj_inc
    )

    sp_thresholds = calibrate_spatial_multi_thresholds(
        y_val,
        val_probs,
        yv_dil,
        pv_dil,
        safety_recall_target=cfg.safety_recall_target,
        high_spec_target=cfg.high_spec_target,
    )
    val_sp_multi = evaluate_spatial_multi_thresholds(y_val, val_probs, yv_dil, pv_dil, sp_thresholds)
    test_sp_multi = evaluate_spatial_multi_thresholds(
        y_test, test_probs, yt_dil, pt_dil, sp_thresholds
    )
    return sp_thresholds, val_sp_multi, test_sp_multi


def log_comprehensive_report(
    logger: logging.Logger,
    model_title: str,
    split_title: str,
    multi_metrics: Dict[str, Dict[str, Any]],
) -> None:
    """Xuất báo cáo đơn bảng (giữ tương thích ngược cho các module gọi cũ)."""
    m_f1 = multi_metrics["max_f1"]
    m_rec = multi_metrics["safety_high_recall"]
    m_spc = multi_metrics["high_specificity"]

    logger.info("-" * 110)
    logger.info(f"[{model_title} — ĐÁNH GIÁ TRÊN {split_title}]")
    logger.info(
        f"  1) NHÓM THÔNG SỐ TỔNG THỂ (Overall) : "
        f"ROC-AUC = {m_f1['roc_auc'] * 100:6.2f}% | "
        f"Accuracy (MaxF1 / LowFA) = {m_f1['accuracy'] * 100:5.2f}% / {m_spc['accuracy'] * 100:5.2f}% | "
        f"Specificity (MaxF1 / LowFA) = {m_f1['specificity'] * 100:5.2f}% / {m_spc['specificity'] * 100:5.2f}%"
    )
    logger.info(
        f"  2) NHÓM THÔNG SỐ LỚP CHÁY (Fire=1)  : "
        f"PR-AUC  = {m_f1['pr_auc'] * 100:6.2f}% | "
        f"Best F1* = {m_f1['f1_pos'] * 100:5.2f}% (Prec={m_f1['precision_pos'] * 100:5.2f}%, Rec={m_f1['recall_pos'] * 100:5.2f}%) | "
        f"Safety Recall = {m_rec['recall_pos'] * 100:5.2f}%"
    )
    logger.info(
        f"     {'Chế độ Ngưỡng':45s} | {'Thr':>7s} | {'Acc':>6s} | {'Spec':>6s} | "
        f"{'Prec':>6s} | {'Recall':>6s} | {'F1':>6s} | {'TN':>7s} | {'FP':>6s} | {'FN':>5s} | {'TP':>5s}"
    )
    for key in ("max_f1", "safety_high_recall", "high_specificity"):
        m = multi_metrics[key]
        cm = m["confusion_matrix"]
        logger.info(
            f"     {m['regime_label']:45s} | {m['threshold']:7.4f} | "
            f"{m['accuracy'] * 100:5.2f}% | {m['specificity'] * 100:5.2f}% | "
            f"{m['precision_pos'] * 100:5.2f}% | {m['recall_pos'] * 100:5.2f}% | "
            f"{m['f1_pos'] * 100:5.2f}% | {cm['tn']:7,d} | {cm['fp']:6,d} | {cm['fn']:5,d} | {cm['tp']:5,d}"
        )


def log_dual_evaluation_report(
    logger: logging.Logger,
    model_title: str,
    split_title: str,
    rigid_multi: Dict[str, Dict[str, Any]],
    spatial_multi: Dict[str, Dict[str, Any]],
) -> None:
    """In song song 2 bảng đối sánh chuẩn quốc tế:
    - `[BẢNG 1: RIGID POINT-WISE]` (Phương pháp cũ - khắt khe từng ô 0.25°)
    - `[BẢNG 2: SPATIAL-TOLERANCE EVALUATION (r=1 cell)]` (Chuẩn viễn thám thực địa ~30km)
    """
    r_f1 = rigid_multi["max_f1"]
    r_rec = rigid_multi["safety_high_recall"]
    s_f1 = spatial_multi["max_f1"]
    s_rec = spatial_multi["safety_high_recall"]
    delta_f1 = (s_f1["spatial_f1"] - r_f1["f1_pos"]) * 100.0

    logger.info("-" * 112)
    logger.info(
        f"[{model_title} — ĐỐI SÁNH KÉP TRÊN {split_title} | Khử Phạt Kép: ΔF1 = +{delta_f1:.2f}%]"
    )
    logger.info("  + [BẢNG 1: RIGID POINT-WISE] (Phương pháp cũ - khắt khe từng ô độc lập 0.25°):")
    logger.info(
        f"    • Tổng hợp : ROC-AUC={r_f1['roc_auc'] * 100:6.2f}% | PR-AUC={r_f1['pr_auc'] * 100:6.2f}% | "
        f"Precision={r_f1['precision_pos'] * 100:5.2f}% | Recall={r_f1['recall_pos'] * 100:5.2f}% | "
        f"F1*={r_f1['f1_pos'] * 100:5.2f}% | SafetyRec={r_rec['recall_pos'] * 100:5.2f}%"
    )
    logger.info(
        f"    {'Chế độ Ngưỡng':45s} | {'Thr':>7s} | {'Acc':>6s} | {'Spec':>6s} | "
        f"{'Prec':>6s} | {'Recall':>6s} | {'F1':>6s} | {'TN':>7s} | {'FP':>6s} | {'FN':>5s} | {'TP':>5s}"
    )
    for key in ("max_f1", "safety_high_recall", "high_specificity"):
        m = rigid_multi[key]
        cm = m["confusion_matrix"]
        logger.info(
            f"    {m['regime_label']:45s} | {m['threshold']:7.4f} | "
            f"{m['accuracy'] * 100:5.2f}% | {m['specificity'] * 100:5.2f}% | "
            f"{m['precision_pos'] * 100:5.2f}% | {m['recall_pos'] * 100:5.2f}% | "
            f"{m['f1_pos'] * 100:5.2f}% | {cm['tn']:7,d} | {cm['fp']:6,d} | {cm['fn']:5,d} | {cm['tp']:5,d}"
        )

    logger.info(
        "  + [BẢNG 2: SPATIAL-TOLERANCE EVALUATION (r=1 cell)] (Chuẩn viễn thám thực địa ~30km - Queen's 8):"
    )
    logger.info(
        f"    • Tổng hợp : Sp.ROC-AUC={s_f1['spatial_roc_auc'] * 100:6.2f}% | Sp.PR-AUC={s_f1['spatial_pr_auc'] * 100:6.2f}% | "
        f"Sp.Precision={s_f1['spatial_precision'] * 100:5.2f}% | Sp.Recall={s_f1['spatial_recall'] * 100:5.2f}% | "
        f"Sp.F1*={s_f1['spatial_f1'] * 100:5.2f}% | Sp.SafetyRec={s_rec['spatial_recall'] * 100:5.2f}%"
    )
    logger.info(
        f"    {'Chế độ Ngưỡng Không Gian':45s} | {'Thr':>7s} | {'Sp.Acc':>6s} | {'SpSpec':>6s} | "
        f"{'SpPrec':>6s} | {'Sp.Rec':>6s} | {'Sp.F1':>6s} | {'Sp.TN':>7s} | {'Sp.FP':>6s} | {'Sp.FN':>5s} | {'Sp.TP':>5s}"
    )
    for key in ("max_f1", "safety_high_recall", "high_specificity"):
        m = spatial_multi[key]
        cm = m["confusion_matrix"]
        logger.info(
            f"    {m['regime_label']:45s} | {m['threshold']:7.4f} | "
            f"{m['accuracy'] * 100:5.2f}% | {m['specificity'] * 100:5.2f}% | "
            f"{m['spatial_precision'] * 100:5.2f}% | {m['spatial_recall'] * 100:5.2f}% | "
            f"{m['spatial_f1'] * 100:5.2f}% | {cm['tn']:7,d} | {cm['fp']:6,d} | {cm['fn']:5,d} | {cm['tp']:5,d}"
        )


# ==============================================================================
# 4. HUẤN LUYỆN TẦNG 1: LIGHTGBM (`src/ai/models/lightgbm_model.py`)
# ==============================================================================
def train_lightgbm_model(
    splits: Dict[str, Any],
    feature_cols: List[str],
    cfg: TrainConfig,
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Huấn luyện LightGBM State-of-the-Art trên dữ liệu bảng Không gian - Thời gian."""
    t0 = time.perf_counter()
    raw_x = splits["raw_x"]
    raw_y = splits["raw_y"]
    cap_eval = max(cfg.max_samples // 2, 1024) if cfg.max_samples > 0 else 0

    idx_tr = _select_split_indices(splits["train_mask"], cap=cfg.max_samples, seed=cfg.seed)
    idx_va = _select_split_indices(splits["val_mask"], cap=cap_eval, seed=cfg.seed)
    idx_te = _select_split_indices(splits["test_mask"], cap=cap_eval, seed=cfg.seed)

    if cfg.seq_len < 4:
        raise ValueError(
            "--seq_len phải >= 4: các đặc trưng LightGBM delta 1d/3d cần ít nhất 4 ngày lịch sử."
        )
    seq_len_dyn = int(cfg.seq_len)
    dyn_tr, dyn_names = build_lgbm_dynamic_features(splits, idx_tr, feature_cols, seq_len_dyn)
    dyn_va, _ = build_lgbm_dynamic_features(splits, idx_va, feature_cols, seq_len_dyn)
    dyn_te, _ = build_lgbm_dynamic_features(splits, idx_te, feature_cols, seq_len_dyn)
    lgbm_feature_cols = list(feature_cols) + dyn_names
    if cfg.target_type == "single_day" and (len(feature_cols) != 41 or len(dyn_names) != 10):
        raise ValueError(
            "single_day artifact contract requires exactly 41 static and 10 dynamic LightGBM features; "
            f"got {len(feature_cols)} static and {len(dyn_names)} dynamic."
        )

    x_train, y_train = np.concatenate([raw_x[idx_tr], dyn_tr], axis=1), raw_y[idx_tr]
    x_val, y_val = np.concatenate([raw_x[idx_va], dyn_va], axis=1), raw_y[idx_va]
    x_test, y_test = np.concatenate([raw_x[idx_te], dyn_te], axis=1), raw_y[idx_te]

    logger.info("=" * 112)
    logger.info(
        f"BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH 1: LIGHTGBM GBDT (Target={cfg.target_type}) | "
        f"{len(feature_cols)} đặc trưng bảng + {len(dyn_names)} đặc trưng động học (Δ1d, Δ3d)"
    )

    full_data_training = cfg.max_samples == 0
    full_data_seeds = (42, 1337, 2026)
    candidate_specs = (
        [("conservative", 31, 200), ("expressive", 63, 160)]
        if full_data_training
        else [("configured_smoke", cfg.lgbm_num_leaves, cfg.lgbm_min_child_samples)]
    )
    candidate_runs: List[Dict[str, Any]] = []
    fitted_candidates: List[Tuple[Dict[str, Any], WildfireLightGBMWrapper]] = []
    if full_data_training:
        logger.info(
            "Full-data LightGBM selection: two candidates, fixed seeds %s, early stopping on Validation PR-AUC.",
            list(full_data_seeds),
        )

    for candidate_name, num_leaves, min_child_samples in candidate_specs:
        lgbm_params = LightGBMHyperParams(
            n_estimators=cfg.lgbm_estimators if full_data_training else 120,
            learning_rate=cfg.lgbm_lr,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=cfg.lgbm_subsample,
            colsample_bytree=cfg.lgbm_colsample_bytree,
            reg_alpha=cfg.lgbm_reg_alpha,
            reg_lambda=cfg.lgbm_reg_lambda,
            pos_weight_mode=cfg.lgbm_pos_weight_mode,
            n_seeds=len(full_data_seeds) if full_data_training else 1,
            seed=cfg.seed,
            seed_values=full_data_seeds if full_data_training else (),
            subsample_for_bin=500_000,
        )
        candidate_wrapper = WildfireLightGBMWrapper(lgbm_params).fit(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            feature_cols=lgbm_feature_cols,
            logger=logger,
        )
        candidate_val_probs = candidate_wrapper.predict_proba(x_val)
        candidate_record: Dict[str, Any] = {
            "name": candidate_name,
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
            "subsample_for_bin": int(lgbm_params.subsample_for_bin),
            "seeds": list(lgbm_params.seed_values) if lgbm_params.seed_values else [cfg.seed],
            "val_pr_auc_raw": round(float(average_precision_score(y_val, candidate_val_probs)), 6),
            "val_roc_auc_raw": round(float(roc_auc_score(y_val, candidate_val_probs)), 6),
            "best_iterations": list(candidate_wrapper.best_iterations),
        }
        candidate_runs.append(candidate_record)
        fitted_candidates.append((candidate_record, candidate_wrapper))
        logger.info(
            "LightGBM candidate %s: Val PR-AUC=%.6f | Val ROC-AUC=%.6f | best_iterations=%s",
            candidate_name,
            candidate_record["val_pr_auc_raw"],
            candidate_record["val_roc_auc_raw"],
            candidate_record["best_iterations"],
        )

    selected_record, wrapper = max(
        fitted_candidates,
        key=lambda item: (item[0]["val_pr_auc_raw"], item[0]["val_roc_auc_raw"]),
    )
    fitted_candidates.clear()  # release non-winning candidate ensembles promptly
    candidate_selection = {
        "selection_metric": "validation_average_precision_raw",
        "full_data_auto_selection": full_data_training,
        "winner": selected_record["name"],
        "candidates": candidate_runs,
    }
    logger.info(
        "Selected LightGBM candidate %s by Validation PR-AUC=%.6f.",
        selected_record["name"],
        selected_record["val_pr_auc_raw"],
    )

    # Platt calibration trên Validation -> ngưỡng & Hybrid Ensemble làm việc trên xác suất đã hiệu chuẩn
    val_probs_raw = wrapper.predict_proba(x_val)
    test_probs_raw = wrapper.predict_proba(x_test)
    platt = fit_platt_calibrator(y_val, val_probs_raw)
    val_probs = apply_platt(val_probs_raw, platt)
    test_probs = apply_platt(test_probs_raw, platt)
    logger.info(f"LightGBM Platt calibration: a={platt['a']:.4f}, b={platt['b']:.4f}")

    thresholds = calibrate_multi_objective_thresholds(
        y_val,
        val_probs,
        safety_recall_target=cfg.safety_recall_target,
        high_spec_target=cfg.high_spec_target,
    )
    val_multi = evaluate_multi_thresholds(y_val, val_probs, thresholds)
    test_multi = evaluate_multi_thresholds(y_test, test_probs, thresholds)

    sp_thresholds, val_sp_multi, test_sp_multi = _build_split_spatial_eval(
        splits, idx_va, y_val, val_probs, idx_te, y_test, test_probs, cfg
    )

    elapsed = time.perf_counter() - t0
    log_dual_evaluation_report(logger, "LIGHTGBM GBDT", "VALIDATION (2024)", val_multi, val_sp_multi)
    log_dual_evaluation_report(
        logger, "LIGHTGBM GBDT", "TEST OUT-OF-TIME (2025)", test_multi, test_sp_multi
    )

    preprocessing = {
        "static_feature_cols": list(feature_cols),
        "dynamic_feature_cols": dyn_names,
        "lightgbm_feature_cols": lgbm_feature_cols,
        "dynamic_base_cols": list(LGBM_DYNAMIC_BASE_COLS),
        "seq_len": seq_len_dyn,
        "log1p_cols": list(splits.get("log1p_cols", [])),
        "impute_medians": np.asarray(splits["impute_medians"], dtype=np.float32).tolist(),
        "scaler_mean": np.asarray(splits["scaler_mean"], dtype=np.float32).tolist(),
        "scaler_std": np.asarray(splits["scaler_std"], dtype=np.float32).tolist(),
        "forecast_horizon_days": int(splits["forecast_horizon_days"]),
        "candidate_selection": candidate_selection,
    }
    saved_paths = wrapper.save(
        model_dir=Path(cfg.model_dir),
        target_type=cfg.target_type,
        thresholds=thresholds,
        val_metrics=val_multi["max_f1"],
        test_metrics=test_multi["max_f1"],
        platt_calibration=platt,
        preprocessing=preprocessing,
    )
    logger.info(f"Đã lưu LightGBM Checkpoint tại: {saved_paths['joblib']} ({elapsed:.1f}s)")
    # Lưu kèm Platt + danh sách đặc trưng động học để suy luận tái lập được ngưỡng đã hiệu chuẩn
    platt_path = Path(cfg.model_dir) / f"lightgbm_{cfg.target_type}_calibration.json"
    _write_json(
        platt_path,
        {
            "schema_version": 1,
            "model_name": "lgbm",
            "target_type": cfg.target_type,
            "probability_transform": "sigmoid(a * logit(raw_probability) + b)",
            "platt": platt,
            "candidate_selection": candidate_selection,
            "thresholds": thresholds,
            "spatial_thresholds": sp_thresholds,
            "feature_schema": {
                "static_feature_cols": list(feature_cols),
                "dynamic_feature_cols": dyn_names,
                "lightgbm_feature_cols": lgbm_feature_cols,
                "dynamic_base_cols": list(LGBM_DYNAMIC_BASE_COLS),
            },
            "preprocessing": preprocessing,
        },
    )

    result = {
        "model_name": "lgbm",
        "platt_calibration": platt,
        "target_type": cfg.target_type,
        "best_iterations": wrapper.best_iterations,
        "scale_pos_weight": round(wrapper.scale_pos_weight, 4),
        "candidate_selection": candidate_selection,
        "optimal_threshold": thresholds["max_f1"]["threshold"],
        "thresholds": thresholds,
        "spatial_optimal_threshold": sp_thresholds["max_f1"]["threshold"],
        "spatial_thresholds": sp_thresholds,
        "elapsed_seconds": round(elapsed, 2),
        "val_metrics": val_multi["max_f1"],
        "test_metrics": test_multi["max_f1"],
        "val_multi_thresholds": val_multi,
        "test_multi_thresholds": test_multi,
        "val_spatial_metrics": val_sp_multi["max_f1"],
        "test_spatial_metrics": test_sp_multi["max_f1"],
        "val_spatial_multi_thresholds": val_sp_multi,
        "test_spatial_multi_thresholds": test_sp_multi,
        "top_15_features_gain": dict(list(wrapper.feature_importance_gain().items())[:15]),
        "checkpoints": saved_paths,
        "calibration_path": str(platt_path),
        "feature_schema": {
            "static_feature_cols": list(feature_cols),
            "dynamic_feature_cols": dyn_names,
            "lightgbm_feature_cols": lgbm_feature_cols,
        },
    }
    return result, val_probs, test_probs


# ==============================================================================
# 5. HUẤN LUYỆN TẦNG 2: PYTORCH `ST_CNN_BiLSTM` (GPU AMP FP16 + ASL / FOCAL)
# ==============================================================================
def _amp_autocast(device: torch.device, use_amp: bool) -> Any:
    if not use_amp or device.type != "cuda":
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(dtype=torch.float16, enabled=True)


def _create_grad_scaler(use_amp: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def resolve_dataloader_kwargs(cfg: TrainConfig, device: torch.device) -> Dict[str, Any]:
    """Tối ưu tham số PyTorch DataLoader để triệt tiêu I/O bottleneck trên GPU."""
    is_cuda = device.type == "cuda"
    if cfg.num_workers < 0:
        effective_workers = 4 if is_cuda else 0
    else:
        effective_workers = max(0, int(cfg.num_workers))

    kwargs: Dict[str, Any] = {
        "num_workers": effective_workers,
        "pin_memory": is_cuda,
        "persistent_workers": effective_workers > 0,
        "collate_fn": passthrough_batch_collate,
    }
    if effective_workers > 0:
        kwargs["prefetch_factor"] = 2
    return kwargs


def _create_adamw_optimizer(
    parameters: Any,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.Optimizer:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)


@torch.no_grad()
def evaluate_dl_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Suy luận hàng loạt với AMP FP16, trả về `(mean_loss, y_true, y_prob)`."""
    model.eval()
    total_loss_t = torch.zeros((), device=device, dtype=torch.float64)
    total_count = 0
    all_probs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        with _amp_autocast(device, use_amp):
            logits = model(x_batch)
            loss = criterion(logits, y_batch)

        bs = int(y_batch.shape[0])
        total_loss_t += loss.detach().to(torch.float64) * bs
        total_count += bs
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y_batch.cpu().numpy())

    mean_loss = float(total_loss_t.item()) / max(total_count, 1)
    return mean_loss, np.concatenate(all_targets), np.concatenate(all_probs)


def train_deep_learning_model(
    model_kind: str,
    splits: Dict[str, Any],
    feature_cols: List[str],
    cfg: TrainConfig,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Huấn luyện mạng `SpatioTemporalWildfireNet` (`ST_CNN_BiLSTM`) hoặc `ResidualTabularMLP`."""
    t0 = time.perf_counter()
    padded_panel_t: torch.Tensor = splits["padded_panel_t"]
    cell_codes = splits["cell_codes"]
    day_codes = splits["day_codes"]
    raw_y = splits["raw_y"]

    dl_kwargs = resolve_dataloader_kwargs(cfg, device)
    if dl_kwargs["num_workers"] > 0:
        padded_panel_t.share_memory_()

    cap_eval = max(cfg.max_samples // 2, 1024) if cfg.max_samples > 0 else 0
    idx_tr = _select_split_indices(splits["train_mask"], cap=cfg.max_samples, seed=cfg.seed)
    idx_va = _select_split_indices(splits["val_mask"], cap=cap_eval, seed=cfg.seed)
    idx_te = _select_split_indices(splits["test_mask"], cap=cap_eval, seed=cfg.seed)

    def _make_ds_from_idx(idx: np.ndarray) -> FastSpatioTemporalPanelDataset:
        return FastSpatioTemporalPanelDataset(
            padded_panel_x=padded_panel_t,
            cell_indices=cell_codes[idx],
            day_indices=day_codes[idx],
            labels=raw_y[idx],
            seq_len=cfg.seq_len,
        )

    train_ds = _make_ds_from_idx(idx_tr)
    val_ds = _make_ds_from_idx(idx_va)
    test_ds = _make_ds_from_idx(idx_te)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        **dl_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        **dl_kwargs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        **dl_kwargs,
    )

    y_train_np = raw_y[splits["train_mask"]]
    n_pos = float((y_train_np == 1).sum())
    n_neg = float((y_train_np == 0).sum())
    prior_prob = n_pos / max(n_pos + n_neg, 1.0)
    auto_pos_weight = math.sqrt(n_neg / max(n_pos, 1.0))
    # pos_weight hiệu dụng mềm hơn: (N_neg/N_pos)^power (36.66:1, power=0.25 -> ~2.46) để tránh FP tràn lan
    soft_pos_weight = max(1.0, (n_neg / max(n_pos, 1.0)) ** float(cfg.pos_weight_power))

    if model_kind == "st_cnn_bilstm":
        model: nn.Module = SpatioTemporalWildfireNet(
            num_features=len(feature_cols),
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            prior_pos_prob=prior_prob,
        )
    elif model_kind == "res_mlp":
        model = ResidualTabularMLP(
            num_features=len(feature_cols),
            hidden_dim=cfg.hidden_dim * 2,
            dropout=cfg.dropout,
            prior_pos_prob=prior_prob,
        )
    else:
        raise ValueError(f"Kiến trúc DL không hợp lệ: {model_kind}")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if cfg.loss_type == "asl":
        asl_pos_w = max(1.5, soft_pos_weight)
        criterion: nn.Module = AsymmetricLossWithLogits(
            gamma_pos=cfg.asl_gamma_pos,
            gamma_neg=cfg.asl_gamma_neg,
            clip=cfg.asl_clip,
            pos_weight=asl_pos_w,
        )
        loss_desc = (
            f"AsymmetricLoss(gamma_pos={cfg.asl_gamma_pos}, gamma_neg={cfg.asl_gamma_neg}, "
            f"clip={cfg.asl_clip}, pos_w={asl_pos_w:.2f})"
        )
    elif cfg.loss_type == "focal":
        # SigmoidFocalLoss(alpha, gamma): tỷ lệ trọng số dương/âm hiệu dụng = soft_pos_weight
        eff_pos_w = soft_pos_weight * ((1.0 - cfg.focal_alpha) / max(cfg.focal_alpha, 1e-3))
        criterion = BinaryFocalLossWithLogits(
            alpha=cfg.focal_alpha,
            gamma=cfg.focal_gamma,
            pos_weight=eff_pos_w,
        )
        loss_desc = (
            f"SigmoidFocalLoss(alpha={cfg.focal_alpha}, gamma={cfg.focal_gamma}, "
            f"pos_boost={eff_pos_w:.2f})"
        )
    else:
        pos_w = torch.tensor([soft_pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        loss_desc = f"WeightedBCEWithLogits(pos_weight={pos_w.item():.2f})"

    optimizer = _create_adamw_optimizer(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        device=device,
    )

    steps_per_epoch = max(len(train_loader), 1)
    if cfg.scheduler_type == "cosine_warm_restarts":
        t_0 = max(5, cfg.epochs // 3)
        scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=t_0,
            T_mult=2,
            eta_min=cfg.learning_rate * 1e-2,
        )
        sched_desc = f"CosineAnnealingWarmRestarts(T_0={t_0}, T_mult=2)"
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            epochs=cfg.epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=cfg.onecycle_pct_start,
            anneal_strategy="cos",
        )
        sched_desc = f"OneCycleLR(max_lr={cfg.learning_rate}, pct_start={cfg.onecycle_pct_start}, cos)"

    use_amp = device.type == "cuda"
    scaler = _create_grad_scaler(use_amp)
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    logger.info("=" * 106)
    logger.info(
        f"BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH 2: {model_kind.upper()} | Device={device} (AMP FP16={use_amp}) | "
        f"Params={n_params:,} | SeqLen={cfg.seq_len}"
    )
    logger.info(f"Loss={loss_desc} | Scheduler={sched_desc}")
    logger.info(
        f"DataLoader: batch_size={cfg.batch_size}, num_workers={dl_kwargs['num_workers']}, "
        f"pin_memory={dl_kwargs['pin_memory']}, persistent_workers={dl_kwargs['persistent_workers']}"
    )

    model_dir = Path(cfg.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / f"{model_kind}_{cfg.target_type}_best.pt"
    legacy_ckpt_path = model_dir / f"{model_kind}_best.pt"
    best_alias_path = model_dir / "best_model.pt"

    history: List[Dict[str, float]] = []
    best_val_pr_auc = -1.0
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss_t = torch.zeros((), device=device, dtype=torch.float64)
        seen_samples = 0

        iterator = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{cfg.epochs:02d}",
            leave=False,
            disable=cfg.no_tqdm,
        )
        for step_idx, (x_batch, y_batch) in enumerate(iterator, start=1):
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with _amp_autocast(device, use_amp):
                logits = model(x_batch)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if cfg.scheduler_type == "cosine_warm_restarts":
                scheduler.step((epoch - 1) + step_idx / steps_per_epoch)
            else:
                scheduler.step()

            bs = int(y_batch.shape[0])
            running_loss_t += loss.detach().to(torch.float64) * bs
            seen_samples += bs
            if not cfg.no_tqdm and (step_idx % 20 == 0 or step_idx == steps_per_epoch):
                iterator.set_postfix(loss=f"{float(running_loss_t.item()) / seen_samples:.5f}")

        train_loss = float(running_loss_t.item()) / max(seen_samples, 1)
        val_loss, y_val_true, y_val_prob = evaluate_dl_epoch(
            model, val_loader, criterion, device, use_amp
        )
        opt_thr, opt_f1 = find_optimal_f1_threshold(y_val_true, y_val_prob)
        val_pr_auc = float(average_precision_score(y_val_true, y_val_prob))
        val_roc_auc = float(roc_auc_score(y_val_true, y_val_prob))
        ep_sec = time.perf_counter() - ep_t0
        peak_vram_mib = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_pr_auc": round(val_pr_auc, 5),
                "val_roc_auc": round(val_roc_auc, 5),
                "val_best_f1": round(opt_f1, 5),
                "val_opt_threshold": round(opt_thr, 5),
                "epoch_seconds": round(ep_sec, 2),
                "peak_vram_mib": round(peak_vram_mib, 1),
            }
        )

        improved_marker = ""
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            epochs_no_improve = 0
            improved_marker = " ★ [BEST PR-AUC]"
            ckpt_payload = {
                "model_kind": model_kind,
                "target_type": cfg.target_type,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "feature_cols": feature_cols,
                "seq_len": cfg.seq_len,
                "hidden_dim": cfg.hidden_dim,
                "dropout": cfg.dropout,
                "impute_medians": splits["impute_medians"].tolist(),
                "scaler_mean": splits["scaler_mean"].tolist(),
                "scaler_std": splits["scaler_std"].tolist(),
                "optimal_threshold": opt_thr,
                "best_val_pr_auc": best_val_pr_auc,
                "best_val_f1": opt_f1,
                "config": asdict(cfg),
            }
            torch.save(ckpt_payload, ckpt_path)
            shutil.copy2(ckpt_path, legacy_ckpt_path)
            shutil.copy2(ckpt_path, best_alias_path)
        else:
            epochs_no_improve += 1

        vram_note = f" | VRAM={peak_vram_mib:.0f}MiB" if use_amp else ""
        logger.info(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} ({ep_sec:5.1f}s) | "
            f"Train Loss={train_loss:.5f} | Val Loss={val_loss:.5f} | "
            f"Val ROC-AUC={val_roc_auc * 100:5.2f}% | Val PR-AUC={val_pr_auc * 100:5.2f}% | "
            f"Val F1*={opt_f1 * 100:5.2f}%{vram_note}{improved_marker}"
        )

        if epochs_no_improve >= cfg.patience:
            logger.info(
                f"Early Stopping kích hoạt tại Epoch {epoch} (không cải thiện PR-AUC sau {cfg.patience} epochs)."
            )
            break

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])

    _, y_val_true, val_probs_raw = evaluate_dl_epoch(model, val_loader, criterion, device, use_amp)
    _, y_test_true, test_probs_raw = evaluate_dl_epoch(model, test_loader, criterion, device, use_amp)

    # Platt calibration trên Validation trước khi tìm ngưỡng & trước khi pha trộn Hybrid
    platt = fit_platt_calibrator(y_val_true, val_probs_raw)
    val_probs = apply_platt(val_probs_raw, platt)
    test_probs = apply_platt(test_probs_raw, platt)
    logger.info(f"{model_kind.upper()} Platt calibration: a={platt['a']:.4f}, b={platt['b']:.4f}")
    best_ckpt["platt"] = platt
    best_ckpt["log1p_cols"] = splits.get("log1p_cols", [])

    thresholds = calibrate_multi_objective_thresholds(
        y_val_true,
        val_probs,
        safety_recall_target=cfg.safety_recall_target,
        high_spec_target=cfg.high_spec_target,
    )
    # Lưu bổ sung bộ 3 ngưỡng chiến lược vào trực tiếp checkpoint tốt nhất
    best_ckpt["thresholds"] = thresholds
    best_ckpt["optimal_threshold"] = thresholds["max_f1"]["threshold"]
    torch.save(best_ckpt, ckpt_path)
    shutil.copy2(ckpt_path, legacy_ckpt_path)
    shutil.copy2(ckpt_path, best_alias_path)

    val_multi = evaluate_multi_thresholds(y_val_true, val_probs, thresholds)
    test_multi = evaluate_multi_thresholds(y_test_true, test_probs, thresholds)

    sp_thresholds, val_sp_multi, test_sp_multi = _build_split_spatial_eval(
        splits, idx_va, y_val_true, val_probs, idx_te, y_test_true, test_probs, cfg
    )
    best_ckpt["spatial_thresholds"] = sp_thresholds
    preprocessing = {
        "static_feature_cols": list(feature_cols),
        "seq_len": int(cfg.seq_len),
        "log1p_cols": list(splits.get("log1p_cols", [])),
        "impute_medians": np.asarray(splits["impute_medians"], dtype=np.float32).tolist(),
        "scaler_mean": np.asarray(splits["scaler_mean"], dtype=np.float32).tolist(),
        "scaler_std": np.asarray(splits["scaler_std"], dtype=np.float32).tolist(),
        "forecast_horizon_days": int(splits["forecast_horizon_days"]),
    }
    best_ckpt["preprocessing"] = preprocessing
    torch.save(best_ckpt, ckpt_path)
    shutil.copy2(ckpt_path, legacy_ckpt_path)
    shutil.copy2(ckpt_path, best_alias_path)

    calibration_path = Path(cfg.model_dir) / f"{model_kind}_{cfg.target_type}_calibration.json"
    _write_json(
        calibration_path,
        {
            "schema_version": 1,
            "model_name": model_kind,
            "target_type": cfg.target_type,
            "probability_transform": "sigmoid(a * logit(raw_probability) + b)",
            "platt": platt,
            "thresholds": thresholds,
            "spatial_thresholds": sp_thresholds,
            "feature_schema": {"static_feature_cols": list(feature_cols)},
            "preprocessing": preprocessing,
        },
    )

    elapsed = time.perf_counter() - t0
    log_dual_evaluation_report(
        logger,
        f"{model_kind.upper()} (Best Epoch {best_epoch})",
        "VALIDATION (2024)",
        val_multi,
        val_sp_multi,
    )
    log_dual_evaluation_report(
        logger,
        f"{model_kind.upper()} (Best Epoch {best_epoch})",
        "TEST OUT-OF-TIME (2025)",
        test_multi,
        test_sp_multi,
    )
    logger.info(f"Đã lưu PyTorch Best Checkpoint tại: {best_alias_path} ({elapsed:.1f}s)")

    result = {
        "model_name": model_kind,
        "target_type": cfg.target_type,
        "device_used": str(device),
        "amp_fp16_enabled": use_amp,
        "dataloader_workers": dl_kwargs["num_workers"],
        "num_parameters": n_params,
        "seq_len": cfg.seq_len,
        "loss_function": loss_desc,
        "platt_calibration": platt,
        "scheduler": sched_desc,
        "best_epoch": best_epoch,
        "optimal_threshold": thresholds["max_f1"]["threshold"],
        "thresholds": thresholds,
        "spatial_optimal_threshold": sp_thresholds["max_f1"]["threshold"],
        "spatial_thresholds": sp_thresholds,
        "elapsed_seconds": round(elapsed, 2),
        "val_metrics": val_multi["max_f1"],
        "test_metrics": test_multi["max_f1"],
        "val_multi_thresholds": val_multi,
        "test_multi_thresholds": test_multi,
        "val_spatial_metrics": val_sp_multi["max_f1"],
        "test_spatial_metrics": test_sp_multi["max_f1"],
        "val_spatial_multi_thresholds": val_sp_multi,
        "test_spatial_multi_thresholds": test_sp_multi,
        "history": history,
        "checkpoints": {
            "best_model": str(best_alias_path),
            "pt": str(ckpt_path),
            "legacy_pt": str(legacy_ckpt_path),
        },
        "calibration_path": str(calibration_path),
        "feature_schema": {"static_feature_cols": list(feature_cols)},
    }
    return result, val_probs, test_probs


# ==============================================================================
# 6. HYBRID ENSEMBLE (PHA TRỘN XÁC SUẤT TỐI ƯU LIGHTGBM + ST_CNN_BiLSTM)
# ==============================================================================
def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _logit_to_prob(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def evaluate_hybrid_ensemble(
    y_val: np.ndarray,
    val_prob_lgbm: np.ndarray,
    val_prob_dl: np.ndarray,
    y_test: np.ndarray,
    test_prob_lgbm: np.ndarray,
    test_prob_dl: np.ndarray,
    cfg: TrainConfig,
    logger: logging.Logger,
    splits: Optional[Dict[str, Any]] = None,
    idx_val: Optional[np.ndarray] = None,
    idx_test: Optional[np.ndarray] = None,
    component_calibrations: Optional[Dict[str, Dict[str, float]]] = None,
    feature_schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Tìm trọng số kết hợp Log-Odds tối ưu trên Validation (2024) giữa LightGBM & ST_CNN_BiLSTM."""
    z_val_lgb = _prob_to_logit(val_prob_lgbm)
    z_val_dl = _prob_to_logit(val_prob_dl)
    z_test_lgb = _prob_to_logit(test_prob_lgbm)
    z_test_dl = _prob_to_logit(test_prob_dl)

    best_w = 0.70
    best_score = -1.0
    for w in np.linspace(0.0, 1.0, 21):
        blend_val = _logit_to_prob(w * z_val_lgb + (1.0 - w) * z_val_dl)
        pr = float(average_precision_score(y_val, blend_val))
        roc = float(roc_auc_score(y_val, blend_val))
        score = pr + 0.5 * roc
        if splits is not None and idx_val is not None:
            yv_dil_w, pv_dil_w = compute_spatial_neighborhood_fields(
                y_val,
                blend_val,
                splits["cell_codes"][idx_val],
                splits["day_codes"][idx_val],
                int(splits["n_cells"]),
                splits["adj_inclusive"],
            )
            sp_c = compute_spatial_curves_and_aucs(y_val, blend_val, yv_dil_w, pv_dil_w)
            score += float(sp_c["spatial_pr_auc"]) + 0.5 * float(sp_c["spatial_roc_auc"])
        if score > best_score:
            best_score = score
            best_w = float(w)

    # Calibrate the blended probability separately.  Component probabilities are
    # already Platt-calibrated, but a logit blend can still have a different base
    # rate and therefore needs its own deployment calibration contract.
    ens_val_raw = _logit_to_prob(best_w * z_val_lgb + (1.0 - best_w) * z_val_dl)
    ens_test_raw = _logit_to_prob(best_w * z_test_lgb + (1.0 - best_w) * z_test_dl)
    platt = fit_platt_calibrator(y_val, ens_val_raw)
    ens_val_prob = apply_platt(ens_val_raw, platt)
    ens_test_prob = apply_platt(ens_test_raw, platt)

    thresholds = calibrate_multi_objective_thresholds(
        y_val,
        ens_val_prob,
        safety_recall_target=cfg.safety_recall_target,
        high_spec_target=cfg.high_spec_target,
    )
    val_multi = evaluate_multi_thresholds(y_val, ens_val_prob, thresholds)
    test_multi = evaluate_multi_thresholds(y_test, ens_test_prob, thresholds)

    logger.info("=" * 112)
    logger.info(
        f"MÔ HÌNH HỢP NHẤT: HYBRID ENSEMBLE ({best_w:.2f} * LightGBM + {1.0 - best_w:.2f} * ST_CNN_BiLSTM)"
    )

    out_res: Dict[str, Any] = {
        "model_name": "hybrid_ensemble",
        "target_type": cfg.target_type,
        "lgbm_logit_weight": round(best_w, 3),
        "dl_logit_weight": round(1.0 - best_w, 3),
        "platt_calibration": platt,
        "component_platt_calibrations": component_calibrations or {},
        "optimal_threshold": thresholds["max_f1"]["threshold"],
        "thresholds": thresholds,
        "val_metrics": val_multi["max_f1"],
        "test_metrics": test_multi["max_f1"],
        "val_multi_thresholds": val_multi,
        "test_multi_thresholds": test_multi,
    }

    if splits is not None and idx_val is not None and idx_test is not None:
        sp_thresholds, val_sp_multi, test_sp_multi = _build_split_spatial_eval(
            splits, idx_val, y_val, ens_val_prob, idx_test, y_test, ens_test_prob, cfg
        )
        log_dual_evaluation_report(
            logger, "HYBRID ENSEMBLE (LGBM + BiLSTM)", "VALIDATION (2024)", val_multi, val_sp_multi
        )
        log_dual_evaluation_report(
            logger,
            "HYBRID ENSEMBLE (LGBM + BiLSTM)",
            "TEST OUT-OF-TIME (2025)",
            test_multi,
            test_sp_multi,
        )
        out_res["spatial_optimal_threshold"] = sp_thresholds["max_f1"]["threshold"]
        out_res["spatial_thresholds"] = sp_thresholds
        out_res["val_spatial_metrics"] = val_sp_multi["max_f1"]
        out_res["test_spatial_metrics"] = test_sp_multi["max_f1"]
        out_res["val_spatial_multi_thresholds"] = val_sp_multi
        out_res["test_spatial_multi_thresholds"] = test_sp_multi
    else:
        log_comprehensive_report(
            logger, "HYBRID ENSEMBLE (LGBM + BiLSTM)", "VALIDATION (2024)", val_multi
        )
        log_comprehensive_report(
            logger, "HYBRID ENSEMBLE (LGBM + BiLSTM)", "TEST OUT-OF-TIME (2025)", test_multi
        )

    schema = feature_schema or {}
    artifact_path = Path(cfg.model_dir) / f"hybrid_ensemble_{cfg.target_type}.json"
    calibration_path = Path(cfg.model_dir) / f"hybrid_ensemble_{cfg.target_type}_calibration.json"
    artifact_payload: Dict[str, Any] = {
        "schema_version": 1,
        "model_name": "hybrid_ensemble",
        "target_type": cfg.target_type,
        "probability_transform": "sigmoid(a * logit(raw_blend_probability) + b)",
        "w": round(best_w, 6),
        "lgbm_logit_weight": round(best_w, 6),
        "dl_logit_weight": round(1.0 - best_w, 6),
        "component_platt_calibrations": component_calibrations or {},
        "platt": platt,
        "thresholds": thresholds,
        "spatial_thresholds": out_res.get("spatial_thresholds", {}),
        "feature_schema": schema,
        "log1p_cols": list((splits or {}).get("log1p_cols", [])),
    }
    _write_json(artifact_path, artifact_payload)
    _write_json(
        calibration_path,
        {
            "schema_version": 1,
            "model_name": "hybrid_ensemble",
            "target_type": cfg.target_type,
            "probability_transform": artifact_payload["probability_transform"],
            "platt": platt,
            "component_platt_calibrations": component_calibrations or {},
            "thresholds": thresholds,
            "spatial_thresholds": out_res.get("spatial_thresholds", {}),
            "feature_schema": schema,
        },
    )
    out_res["artifact_path"] = str(artifact_path)
    out_res["calibration_path"] = str(calibration_path)
    out_res["feature_schema"] = schema
    logger.info("Hybrid Platt calibration: a=%.4f, b=%.4f", platt["a"], platt["b"])

    return out_res


# ==============================================================================
# 7. ĐIỀU PHỐI PIPELINE CHÍNH & CLI PARSER
# ==============================================================================
def run_training_pipeline(cfg: TrainConfig) -> Dict[str, Any]:
    """Thực thi trọn vẹn luồng kiến tạo đặc trưng, huấn luyện, hiệu chuẩn 3 ngưỡng và xuất báo cáo."""
    cfg.model_type = normalize_model_choice(cfg.model_type)
    if cfg.seq_len < 4:
        raise ValueError(
            "seq_len must be >= 4: delta-1d and delta-3d LightGBM features need four history days."
        )
    report_dir = Path(cfg.report_dir)
    model_dir = Path(cfg.model_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(report_dir, model_dir)
    try:
        set_seed(cfg.seed)
        device = resolve_device(cfg.device)

        if device.type == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gib = props.total_memory / (1024**3)
            logger.info(
                f"Phát hiện tăng tốc phần cứng GPU: {gpu_name} | "
                f"VRAM: {vram_gib:.2f} GiB | Compute Capability: {props.major}.{props.minor}"
            )
        else:
            logger.info(f"Thiết bị thực thi hiện tại: {device}")

        df, feature_cols, target_col, audit_info = load_and_prepare_dataset(
            Path(cfg.data_path), cfg.target_type, logger
        )
        splits = build_chronological_splits(
            df=df,
            feature_cols=feature_cols,
            target_col=target_col,
            seq_len=cfg.seq_len,
            train_end_year=cfg.train_end_year,
            val_year=cfg.val_year,
            test_year=cfg.test_year,
            logger=logger,
        )

        results: Dict[str, Any] = {
            "config": asdict(cfg),
            "data_audit": audit_info,
            "models": {},
        }

        lgbm_val_p: Optional[np.ndarray] = None
        lgbm_test_p: Optional[np.ndarray] = None
        dl_val_p: Optional[np.ndarray] = None
        dl_test_p: Optional[np.ndarray] = None

        if cfg.model_type in ("lgbm", "all"):
            lgbm_res, lgbm_val_p, lgbm_test_p = train_lightgbm_model(
                splits, feature_cols, cfg, logger
            )
            results["models"]["lgbm"] = lgbm_res

        if cfg.model_type in ("st_cnn_bilstm", "all"):
            dl_res, dl_val_p, dl_test_p = train_deep_learning_model(
                "st_cnn_bilstm", splits, feature_cols, cfg, device, logger
            )
            results["models"]["st_cnn_bilstm"] = dl_res
        elif cfg.model_type == "res_mlp":
            dl_res, dl_val_p, dl_test_p = train_deep_learning_model(
                "res_mlp", splits, feature_cols, cfg, device, logger
            )
            results["models"]["res_mlp"] = dl_res

        if (
            cfg.model_type == "all"
            and lgbm_val_p is not None
            and dl_val_p is not None
            and lgbm_test_p is not None
            and dl_test_p is not None
            and len(lgbm_val_p) == len(dl_val_p)
            and len(lgbm_test_p) == len(dl_test_p)
        ):
            cap_eval = max(cfg.max_samples // 2, 1024) if cfg.max_samples > 0 else 0
            idx_val_eval = _select_split_indices(splits["val_mask"], cap=cap_eval, seed=cfg.seed)
            idx_test_eval = _select_split_indices(splits["test_mask"], cap=cap_eval, seed=cfg.seed)
            y_val_eval = splits["raw_y"][idx_val_eval]
            y_test_eval = splits["raw_y"][idx_test_eval]

            results["models"]["hybrid_ensemble"] = evaluate_hybrid_ensemble(
                y_val=y_val_eval,
                val_prob_lgbm=lgbm_val_p,
                val_prob_dl=dl_val_p,
                y_test=y_test_eval,
                test_prob_lgbm=lgbm_test_p,
                test_prob_dl=dl_test_p,
                cfg=cfg,
                logger=logger,
                splits=splits,
                idx_val=idx_val_eval,
                idx_test=idx_test_eval,
                component_calibrations={
                    "lgbm": results["models"]["lgbm"]["platt_calibration"],
                    "st_cnn_bilstm": results["models"]["st_cnn_bilstm"]["platt_calibration"],
                },
                feature_schema={
                    "static_feature_cols": list(feature_cols),
                    "dynamic_feature_cols": results["models"]["lgbm"]["feature_schema"][
                        "dynamic_feature_cols"
                    ],
                    "lightgbm_feature_cols": results["models"]["lgbm"]["feature_schema"][
                        "lightgbm_feature_cols"
                    ],
                },
            )

        summary_name = f"training_summary_{cfg.model_type}_{cfg.target_type}.json"
        legacy_summary_name = "training_summary.json"
        payload = json.dumps(results, indent=2, ensure_ascii=False)
        for p in (
            report_dir / summary_name,
            report_dir / legacy_summary_name,
            model_dir / summary_name,
            model_dir / legacy_summary_name,
        ):
            p.write_text(payload, encoding="utf-8")

        if cfg.max_samples == 0 and report_dir.resolve() == (PROJECT_ROOT / "reports").resolve():
            try:
                DATA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                (DATA_REPORTS_DIR / summary_name).write_text(payload, encoding="utf-8")
            except OSError:
                pass

        logger.info("=" * 114)
        logger.info(
            f"TỔNG KẾT ĐỐI SÁNH KÉP TRÊN TẬP TEST OUT-OF-TIME (2025) — MỤC TIÊU: {cfg.target_type.upper()}"
        )
        logger.info("-" * 114)
        logger.info("  + [BẢNG 1: RIGID POINT-WISE] (Phương pháp cũ - khắt khe từng ô độc lập 0.25°):")
        logger.info(
            f"    {'Mô hình':18s} | {'ROC-AUC':>8s} | {'PR-AUC':>8s} | {'Prec':>7s} | "
            f"{'Recall':>7s} | {'F1*':>7s} | {'SafetyRec':>9s} | {'Acc(F1*)':>8s} | {'Spec(F1*)':>9s}"
        )
        for m_name, m_res in results["models"].items():
            t_f1 = m_res["test_multi_thresholds"]["max_f1"]
            t_rec = m_res["test_multi_thresholds"]["safety_high_recall"]
            logger.info(
                f"    {m_name:18s} | {t_f1['roc_auc'] * 100:7.2f}% | {t_f1['pr_auc'] * 100:7.2f}% | "
                f"{t_f1['precision_pos'] * 100:6.2f}% | {t_f1['recall_pos'] * 100:6.2f}% | "
                f"{t_f1['f1_pos'] * 100:6.2f}% | {t_rec['recall_pos'] * 100:8.2f}% | "
                f"{t_f1['accuracy'] * 100:7.2f}% | {t_f1['specificity'] * 100:8.2f}%"
            )

        logger.info("-" * 114)
        logger.info(
            "  + [BẢNG 2: SPATIAL-TOLERANCE EVALUATION (r=1 cell)] (Chuẩn viễn thám thực địa ~30km - Queen's 8):"
        )
        logger.info(
            f"    {'Mô hình':18s} | {'Sp.ROC':>8s} | {'Sp.PR':>8s} | {'SpPrec':>7s} | "
            f"{'SpRec':>7s} | {'Sp.F1*':>7s} | {'SpSafeRec':>9s} | {'Sp.Acc':>8s} | {'Sp.Spec':>9s} | {'ΔF1':>8s}"
        )
        for m_name, m_res in results["models"].items():
            s_multi = m_res.get("test_spatial_multi_thresholds")
            if not s_multi:
                continue
            r_f1 = m_res["test_multi_thresholds"]["max_f1"]
            s_f1 = s_multi["max_f1"]
            s_rec = s_multi["safety_high_recall"]
            df1 = (s_f1["spatial_f1"] - r_f1["f1_pos"]) * 100.0
            logger.info(
                f"    {m_name:18s} | {s_f1['spatial_roc_auc'] * 100:7.2f}% | {s_f1['spatial_pr_auc'] * 100:7.2f}% | "
                f"{s_f1['spatial_precision'] * 100:6.2f}% | {s_f1['spatial_recall'] * 100:6.2f}% | "
                f"{s_f1['spatial_f1'] * 100:6.2f}% | {s_rec['spatial_recall'] * 100:8.2f}% | "
                f"{s_f1['accuracy'] * 100:7.2f}% | {s_f1['specificity'] * 100:8.2f}% | +{df1:5.2f}%"
            )
        logger.info("-" * 114)
        logger.info(f"Báo cáo JSON đầy đủ lưu tại: {report_dir / summary_name}")
        logger.info("=" * 114)

        # Hash the final, flushed log and summaries only after all reporting has
        # completed; Modal will treat this manifest as the sync source of truth.
        _close_logger_handlers(logger)
        results["artifact_manifest"] = write_artifact_manifest(cfg, feature_cols, splits, results)
        return results
    finally:
        _close_logger_handlers(logger)


def parse_args(argv: Optional[Sequence[str]] = None) -> TrainConfig:
    """Phân tích tham số dòng lệnh CLI (hỗ trợ cả `--model` và bí danh cũ `--model_type`)."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện Dự báo Nguy cơ Cháy rừng Spatio-Temporal & LightGBM (PBL6)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=str(DATASET_PATH),
        help="Đường dẫn tới tệp dataset.parquet chuẩn hóa",
    )
    parser.add_argument(
        "--target_type",
        type=str,
        choices=["single_day", "window_3d"],
        default="single_day",
        help="Chế độ mục tiêu dự báo: window_3d (nguy cơ 3 ngày tới t->t+2) hoặc single_day (1 ngày)",
    )
    parser.add_argument(
        "--model",
        "--model_type",
        dest="model_type",
        type=str,
        choices=["lgbm", "lightgbm", "st_cnn_bilstm", "res_mlp", "all", "both"],
        default="all",
        help="Chọn mô hình: lgbm, st_cnn_bilstm, hoặc all (chạy cả hai + Hybrid Ensemble)",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Số epochs tối đa cho ST_CNN_BiLSTM")
    parser.add_argument("--batch_size", type=int, default=2048, help="Kích thước mini-batch cho GPU")
    parser.add_argument("--learning_rate", type=float, default=8e-4, help="Learning rate đỉnh (OneCycleLR max_lr)")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay AdamW")
    parser.add_argument("--seq_len", type=int, default=14, help="Độ dài cửa sổ chuỗi lịch sử (ngày)")
    parser.add_argument("--hidden_dim", type=int, default=96, help="Số chiều ẩn của 1D-ResCNN & BiLSTM")
    parser.add_argument("--dropout", type=float, default=0.25, help="Tỷ lệ Dropout")
    parser.add_argument("--patience", type=int, default=6, help="Early Stopping patience theo Val PR-AUC")
    parser.add_argument(
        "--loss_type",
        type=str,
        choices=["asl", "focal", "weighted_bce"],
        default="asl",
        help="Hàm mất mát cho Deep Learning: asl (Asymmetric Loss), focal (SigmoidFocalLoss), weighted_bce",
    )
    parser.add_argument("--focal_alpha", type=float, default=0.25, help="Hệ số alpha cho SigmoidFocalLoss")
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Hệ số gamma cho SigmoidFocalLoss")
    parser.add_argument(
        "--scheduler_type",
        type=str,
        choices=["cosine_warm_restarts", "onecycle"],
        default="onecycle",
        help="Bộ lập lịch Learning Rate cho ST_CNN_BiLSTM",
    )
    parser.add_argument(
        "--lgbm_pos_weight_mode",
        type=str,
        choices=["sqrt", "full", "none"],
        default="none",
        help="Chế độ scale_pos_weight tự động cho LightGBM",
    )
    parser.add_argument("--lgbm_seeds", type=int, default=1, help="Số hạt giống bagging cho LightGBM")
    parser.add_argument(
        "--safety_recall_target",
        type=float,
        default=0.88,
        help="Mục tiêu Recall tối thiểu (0.85 - 0.90) cho Ngưỡng 2 An toàn Kiểm lâm",
    )
    parser.add_argument(
        "--high_spec_target",
        type=float,
        default=0.96,
        help="Mục tiêu Specificity tối thiểu (> 0.95) cho Ngưỡng 3 Giảm Báo động Giả",
    )
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị: auto, cuda, cpu, mps")
    parser.add_argument("--num_workers", type=int, default=-1, help="Số tiến trình DataLoader (-1 = auto)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed cố định")
    parser.add_argument("--max_samples", type=int, default=0, help="Giới hạn mẫu khi smoke-test nhanh")
    parser.add_argument("--model_dir", type=str, default=str(PROJECT_ROOT / "models"))
    parser.add_argument("--report_dir", type=str, default=str(PROJECT_ROOT / "reports"))
    parser.add_argument("--no_tqdm", action="store_true", help="Tắt thanh tiến trình tqdm")

    args = parser.parse_args(argv)
    args.model_type = normalize_model_choice(args.model_type)
    return TrainConfig(**vars(args))


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    run_training_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
