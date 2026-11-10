"""src/ai/train.py
---------------
CLI & Module Entrypoint chính cho Hệ thống Huấn luyện Dự báo Cháy rừng Không gian - Thời gian:
- Hỗ trợ `--target_type [window_3d | single_day]` (mặc định `window_3d` — Cửa sổ Nguy cơ 72h).
- Hỗ trợ `--model [lgbm | st_cnn_bilstm | all]` (mặc định `all` — chạy cả LightGBM, ST_CNN_BiLSTM
  và hợp nhất Hybrid Ensemble kèm hiệu chuẩn 3 ngưỡng chiến lược).

Ví dụ chạy CLI:
    python -m src.ai.train --model all --target_type window_3d --epochs 20 --batch_size 2048
    python -m src.ai.train --model lgbm --target_type window_3d
    python -m src.ai.train --model st_cnn_bilstm --target_type single_day --epochs 20
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "src").is_dir():
            return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = _resolve_repo_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
    resolve_target_column,
)
from src.ai.training.train import (  # noqa: E402
    AsymmetricLossWithLogits,
    BinaryFocalLossWithLogits,
    GatedResidualBlock,
    ResidualTabularMLP,
    SpatioTemporalWildfireNet,
    TemporalAdditiveAttention,
    TrainConfig,
    calibrate_multi_objective_thresholds,
    calibrate_spatial_multi_thresholds,
    compute_spatial_curves_and_aucs,
    compute_spatial_neighborhood_fields,
    evaluate_binary_predictions,
    evaluate_dl_epoch,
    evaluate_hybrid_ensemble,
    evaluate_multi_thresholds,
    evaluate_spatial_multi_thresholds,
    evaluate_spatial_tolerance_predictions,
    find_optimal_f1_threshold,
    log_dual_evaluation_report,
    normalize_model_choice,
    parse_args,
    resolve_dataloader_kwargs,
    resolve_device,
    run_training_pipeline,
    set_seed,
    train_deep_learning_model,
    train_lightgbm_model,
)

__all__ = [
    "BASE_FEATURE_COLS",
    "DEFAULT_FEATURE_COLS",
    "ENGINEERED_SPATIOTEMPORAL_COLS",
    "FORBIDDEN_TARGET_COLS",
    "INDEX_COLS",
    "AsymmetricLossWithLogits",
    "BinaryFocalLossWithLogits",
    "FastSpatioTemporalPanelDataset",
    "GatedResidualBlock",
    "ResidualTabularMLP",
    "SpatioTemporalWildfireNet",
    "TemporalAdditiveAttention",
    "TrainConfig",
    "build_chronological_splits",
    "build_queen_contiguity_matrices",
    "build_queen_neighbor_map",
    "calibrate_multi_objective_thresholds",
    "calibrate_spatial_multi_thresholds",
    "compute_spatial_curves_and_aucs",
    "compute_spatial_neighborhood_fields",
    "compute_target_fire_3d",
    "detect_and_validate_features",
    "engineer_spatiotemporal_features",
    "evaluate_binary_predictions",
    "evaluate_dl_epoch",
    "evaluate_hybrid_ensemble",
    "evaluate_multi_thresholds",
    "evaluate_spatial_multi_thresholds",
    "evaluate_spatial_tolerance_predictions",
    "find_optimal_f1_threshold",
    "load_and_prepare_dataset",
    "log_dual_evaluation_report",
    "normalize_model_choice",
    "parse_args",
    "resolve_dataloader_kwargs",
    "resolve_device",
    "resolve_target_column",
    "run_training_pipeline",
    "set_seed",
    "train_deep_learning_model",
    "train_lightgbm_model",
    "main",
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    run_training_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
