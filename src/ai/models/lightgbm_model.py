"""src/ai/models/lightgbm_model.py
-------------------------------
State-of-the-Art Gradient Boosted Decision Trees (LightGBM) chuyên biệt cho dữ liệu bảng
Khí tượng - Không gian - Thời gian (Spatio-Temporal Climatic Tabular Forecasting).

Đặc điểm kỹ thuật:
- Tự động tính `scale_pos_weight` dựa trên tỷ lệ mất cân bằng thực tế của tập Train (2021–2023).
- Tận dụng cơ chế Native Missing Value Routing của LightGBM cho các biến lịch sử có NaN.
- Tối ưu hóa trực tiếp trên `average_precision` (PR-AUC) và `auc` (ROC-AUC) với Early Stopping
  trên tập Validation (2024), đánh giá khách quan Out-of-Time trên tập Test (2025).
- Hỗ trợ Multi-Seed Bagging tùy chọn (`n_seeds >= 1`) để đẩy cực đại ROC-AUC, PR-AUC và F1*.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np


@dataclass
class LightGBMHyperParams:
    """Siêu tham số tối ưu cho LightGBM dự báo nguy cơ cháy rừng."""

    n_estimators: int = 1200
    learning_rate: float = 0.045
    num_leaves: int = 63
    max_depth: int = -1
    min_child_samples: int = 140
    subsample: float = 0.82
    subsample_freq: int = 1
    colsample_bytree: float = 0.80
    reg_alpha: float = 2.0
    reg_lambda: float = 10.0
    # Fast out-of-time ablation (2026-11-14) selected calibrated unweighted
    # training over sqrt imbalance weighting for single-day PR-AUC/F1.
    pos_weight_mode: str = "none"  # "sqrt" | "full" | "none"
    stopping_rounds: int = 70
    n_seeds: int = 1  # Mặc định 1 seed hội tụ trong ~25s; truyền --lgbm_seeds 2-3 khi muốn bagging sâu
    seed: int = 42
    # Full 466,440-row training uses every row to construct feature bins.
    subsample_for_bin: int = 500_000
    # Empty keeps the legacy generated sequence; full-data training supplies
    # fixed production seeds through this field.
    seed_values: Tuple[int, ...] = ()
    n_jobs: int = -1


def compute_scale_pos_weight(y_train: np.ndarray, mode: str = "none") -> float:
    """Tính trọng số bù trừ lớp dương tự động từ phân phối nhãn tập Train."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    imbalance = float(n_neg / max(n_pos, 1))
    mode_norm = mode.strip().lower()
    if mode_norm == "full":
        return imbalance
    if mode_norm in ("sqrt", "auto"):
        return math.sqrt(imbalance)
    if mode_norm == "none":
        return 1.0
    raise ValueError(f"pos_weight_mode không hợp lệ: {mode!r}")


class WildfireLightGBMWrapper:
    """Bộ mô hình LightGBM (hỗ trợ đơn mô hình hoặc Multi-Seed Ensemble) cho dự báo cháy rừng."""

    def __init__(self, params: Optional[LightGBMHyperParams] = None) -> None:
        self.params = params or LightGBMHyperParams()
        self.models: List[Any] = []
        self.scale_pos_weight: float = 1.0
        self.best_iterations: List[int] = []
        self.feature_cols: List[str] = []

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        feature_cols: List[str],
        logger: Optional[logging.Logger] = None,
    ) -> "WildfireLightGBMWrapper":
        import lightgbm as lgb

        self.feature_cols = list(feature_cols)
        y_tr_int = np.asarray(y_train, dtype=np.int32)
        y_va_int = np.asarray(y_val, dtype=np.int32)
        self.scale_pos_weight = compute_scale_pos_weight(y_tr_int, self.params.pos_weight_mode)

        configured_seeds = tuple(int(s) for s in self.params.seed_values)
        n_seeds = len(configured_seeds) if configured_seeds else max(1, int(self.params.n_seeds))
        self.models = []
        self.best_iterations = []

        if logger is not None:
            logger.info(
                f"Khởi chạy LightGBM ({n_seeds} seed ensemble) | "
                f"scale_pos_weight={self.scale_pos_weight:.3f} (mode={self.params.pos_weight_mode}) | "
                f"Features={len(self.feature_cols)}"
            )

        for idx in range(n_seeds):
            cur_seed = configured_seeds[idx] if configured_seeds else self.params.seed + idx * 101
            clf = lgb.LGBMClassifier(
                n_estimators=self.params.n_estimators,
                learning_rate=self.params.learning_rate,
                num_leaves=self.params.num_leaves,
                max_depth=self.params.max_depth,
                subsample_for_bin=int(self.params.subsample_for_bin),
                min_child_samples=self.params.min_child_samples,
                subsample=self.params.subsample,
                subsample_freq=self.params.subsample_freq,
                colsample_bytree=self.params.colsample_bytree,
                reg_alpha=self.params.reg_alpha,
                reg_lambda=self.params.reg_lambda,
                scale_pos_weight=self.scale_pos_weight,
                metric="average_precision",
                random_state=cur_seed,
                n_jobs=self.params.n_jobs,
                verbose=-1,
            )

            callbacks = [
                lgb.early_stopping(
                    stopping_rounds=self.params.stopping_rounds,
                    first_metric_only=True,
                    verbose=False,
                ),
            ]
            if idx == 0:
                callbacks.append(lgb.log_evaluation(period=200))

            clf.fit(
                x_train,
                y_tr_int,
                eval_set=[(x_val, y_va_int)],
                # Supplying both metrics makes LightGBM order ``auc`` first,
                # which would silently make first_metric_only stop on ROC-AUC.
                # Keep AP as the sole evaluation metric; ROC-AUC is calculated
                # independently in the candidate report and only tie-breaks it.
                eval_metric="average_precision",
                feature_name=self.feature_cols,
                callbacks=callbacks,
            )
            best_iter = int(clf.best_iteration_ or self.params.n_estimators)
            self.models.append(clf)
            self.best_iterations.append(best_iter)
            if logger is not None:
                logger.info(f"  • Seed #{idx + 1} (seed={cur_seed}) hội tụ tại best_iteration={best_iter}")

        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Dự báo xác suất cháy rừng trung bình trên toàn bộ các booster trong ensemble."""
        if not self.models:
            raise RuntimeError("Mô hình LightGBM chưa được huấn luyện (`fit`).")
        preds = np.zeros(x.shape[0], dtype=np.float64)
        for clf in self.models:
            preds += np.asarray(clf.booster_.predict(x), dtype=np.float64)
        preds /= float(len(self.models))
        return preds

    def feature_importance_gain(self) -> Dict[str, float]:
        """Tính độ quan trọng đặc trưng trung bình theo tổng mức tăng thông tin (Gain)."""
        if not self.models:
            return {}
        gains = np.zeros(len(self.feature_cols), dtype=np.float64)
        for clf in self.models:
            gains += np.asarray(clf.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        gains /= float(len(self.models))
        return dict(
            sorted(
                zip(self.feature_cols, [round(float(v), 2) for v in gains]),
                key=lambda kv: kv[1],
                reverse=True,
            )
        )

    def save(
        self,
        model_dir: Path,
        target_type: str,
        thresholds: Dict[str, Any],
        val_metrics: Dict[str, Any],
        test_metrics: Dict[str, Any],
        platt_calibration: Optional[Dict[str, float]] = None,
        preprocessing: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Lưu cả `.booster` gốc lẫn gói `.joblib` tự chứa cho inference.

        File joblib là artifact triển khai chính: ngoài model và threshold, nó phải
        mang Platt calibration và metadata preprocessing để backend không thể vô
        tình chạy model với contract feature khác lúc train.
        """
        model_dir.mkdir(parents=True, exist_ok=True)
        booster_path = model_dir / f"lightgbm_{target_type}.booster"
        joblib_path = model_dir / f"lightgbm_{target_type}.joblib"
        default_joblib = model_dir / "lightgbm_wildfire.joblib"

        self.models[0].booster_.save_model(str(booster_path))
        payload = {
            "wrapper_params": asdict(self.params),
            "models": self.models,
            "feature_cols": self.feature_cols,
            "target_type": target_type,
            "scale_pos_weight": self.scale_pos_weight,
            "best_iterations": self.best_iterations,
            "optimal_threshold": thresholds["max_f1"]["threshold"],
            "thresholds": thresholds,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "platt_calibration": platt_calibration or {"a": 1.0, "b": 0.0},
            "preprocessing": preprocessing or {},
        }
        joblib.dump(payload, joblib_path)
        joblib.dump(payload, default_joblib)
        return {
            "joblib": str(joblib_path),
            "default_joblib": str(default_joblib),
            "booster": str(booster_path),
        }

