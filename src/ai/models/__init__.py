"""src/ai/models/__init__.py
-------------------------
[AI Models Architecture & Registry]
Sử dụng lazy import (`__getattr__`) cho các lớp PyTorch nhằm triệt tiêu hoàn toàn
vòng lặp phụ thuộc (circular import) khi `src.ai.training.train` nạp `lightgbm_model`.
"""

from typing import Any

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from src.ai.models.lightgbm_model import (
    LightGBMHyperParams,
    WildfireLightGBMWrapper,
    compute_scale_pos_weight,
)

_LAZY_TORCH_EXPORTS = frozenset(
    {
        "SpatioTemporalWildfireNet",
        "ResidualTabularMLP",
        "AsymmetricLossWithLogits",
        "BinaryFocalLossWithLogits",
    }
)


def get_baseline_hist_gbdt(
    random_state: int = 42,
    class_weight: str = "balanced",
    max_iter: int = 200,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    **kwargs: Any,
) -> HistGradientBoostingClassifier:
    """Tạo mô hình HistGradientBoostingClassifier cơ sở."""
    return HistGradientBoostingClassifier(
        random_state=random_state,
        class_weight=class_weight,
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_depth=max_depth,
        **kwargs,
    )


def get_baseline_random_forest(
    n_estimators: int = 150,
    random_state: int = 42,
    class_weight: str = "balanced",
    n_jobs: int = -1,
    **kwargs: Any,
) -> RandomForestClassifier:
    """Tạo mô hình Random Forest cơ sở."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight=class_weight,
        n_jobs=n_jobs,
        **kwargs,
    )


def __getattr__(name: str) -> Any:
    if name in _LAZY_TORCH_EXPORTS:
        from src.ai.training import train as _train_mod

        return getattr(_train_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LightGBMHyperParams",
    "WildfireLightGBMWrapper",
    "compute_scale_pos_weight",
    "SpatioTemporalWildfireNet",
    "ResidualTabularMLP",
    "AsymmetricLossWithLogits",
    "BinaryFocalLossWithLogits",
    "get_baseline_hist_gbdt",
    "get_baseline_random_forest",
]
