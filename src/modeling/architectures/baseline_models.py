"""
src/modeling/architectures/baseline_models.py
---------------------------------------------
[Modeling > Architectures: Mô hình Baseline Đối sánh]
Cung cấp các mô hình nền tảng đối chuẩn chuẩn mực (Scientific Benchmarks):
1. Logistic Regression (với chuẩn hóa StandardScaler)
2. Random Forest Classifier (Bộ rừng ngẫu nhiên 100 cây quyết định)
"""

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


class BaselineModelBuilder:
    """Xây dựng và huấn luyện các mô hình Baseline."""

    @staticmethod
    def build_logistic_regression(random_state: int = 42) -> Pipeline:
        """Mô hình hồi quy Logistic chuẩn hóa."""
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state))
        ])
        return pipeline

    @staticmethod
    def build_random_forest(random_state: int = 42, n_estimators: int = 100) -> RandomForestClassifier:
        """Mô hình Random Forest Classifier kháng quá khớp."""
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=4,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state
        )
        return rf
