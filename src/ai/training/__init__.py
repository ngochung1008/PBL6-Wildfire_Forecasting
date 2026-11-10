"""src/ai/training/__init__.py
---------------------------
[AI Training Package]
Lazy exports để tránh RuntimeWarning & circular import khi chạy `python -m src.ai.training.train`.
"""

from typing import Any

__all__ = [
    "TrainConfig",
    "AsymmetricLossWithLogits",
    "BinaryFocalLossWithLogits",
    "SpatioTemporalWildfireNet",
    "ResidualTabularMLP",
    "calibrate_multi_objective_thresholds",
    "calibrate_spatial_multi_thresholds",
    "compute_spatial_curves_and_aucs",
    "compute_spatial_neighborhood_fields",
    "evaluate_binary_predictions",
    "evaluate_multi_thresholds",
    "evaluate_spatial_multi_thresholds",
    "evaluate_spatial_tolerance_predictions",
    "find_optimal_f1_threshold",
    "log_dual_evaluation_report",
    "run_training_pipeline",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import train as _train_mod

        return getattr(_train_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
