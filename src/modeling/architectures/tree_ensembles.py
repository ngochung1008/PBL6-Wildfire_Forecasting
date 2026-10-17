"""
src/modeling/architectures/tree_ensembles.py
-------------------------------------------
[Modeling > Architectures: Cây Quyết định Tăng cường (Gradient Boosted Trees - SOTA)]
Hai mô hình SOTA dẫn đầu về độ chính xác trên dữ liệu dạng bảng không-thời gian:
1. LightGBM (Light Gradient Boosting Machine)
2. XGBoost (Extreme Gradient Boosting)
"""

from typing import Dict, Any, Optional
import lightgbm as lgb
import xgboost as xgb


class TreeEnsembleBuilder:
    """Xây dựng các mô hình Gradient Boosted Trees SOTA."""

    @staticmethod
    def build_lightgbm(
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 7,
        num_leaves: int = 63,
        random_state: int = 42
    ) -> lgb.LGBMClassifier:
        """Khởi tạo LightGBM Classifier tối ưu cho dự báo cháy rừng."""
        model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=0.85,
            colsample_bytree=0.85,
            class_weight="balanced",
            objective="binary",
            metric="auc",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )
        return model

    @staticmethod
    def build_xgboost(
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        random_state: int = 42
    ) -> xgb.XGBClassifier:
        """Khởi tạo XGBoost Classifier với thuật toán histogram tốc độ cao."""
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric=["auc", "logloss"],
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1
        )
        return model
