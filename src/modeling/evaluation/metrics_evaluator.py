"""
src/modeling/evaluation/metrics_evaluator.py
-------------------------------------------
[Modeling > Evaluation: Đánh giá Toàn diện Đa Thước đo]
Đánh giá chất lượng mô hình trên tập Test Set độc lập theo chuẩn quốc tế:
1. ROC-AUC (Khả năng phân tách)
2. PR-AUC / Average Precision (Độ chính xác trên sự kiện hiếm)
3. F1-Score, Precision, Recall
4. Brier Score (Độ chuẩn xác của xác suất)
5. Ma trận Nhầm lẫn (Confusion Matrix)
"""

from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from src.core.config.settings import EXPORTS_DIR


EVAL_FIGURES_DIR = EXPORTS_DIR / "modeling"
EVAL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


class WildfireMetricsEvaluator:
    """Đánh giá và so sánh đa mô hình dự báo cháy rừng."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or EVAL_FIGURES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate_predictions(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Tính toán toàn bộ các thước đo khoa học cho 1 tập dự đoán."""
        y_pred = (y_proba >= threshold).astype(int)

        roc_auc = float(roc_auc_score(y_true, y_proba))
        pr_auc = float(average_precision_score(y_true, y_proba))
        f1 = float(f1_score(y_true, y_pred, average="binary"))
        f1_macro = float(f1_score(y_true, y_pred, average="macro"))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        acc = float(accuracy_score(y_true, y_pred))
        brier = float(brier_score_loss(y_true, y_proba))

        return {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1_score": round(f1, 4),
            "f1_macro": round(f1_macro, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "accuracy": round(acc, 4),
            "brier_score": round(brier, 4)
        }

    def plot_model_comparison_curves(
        self,
        y_true: np.ndarray,
        models_proba: Dict[str, np.ndarray]
    ) -> Tuple[Path, Path]:
        """Vẽ đường cong ROC và PR Curve so sánh giữa các mô hình."""
        palette = ["#94a3b8", "#3b82f6", "#22c55e", "#ef4444", "#a855f7"]

        # 1. ROC Curves
        fig_roc, ax_roc = plt.subplots(figsize=(8, 6), dpi=300)
        ax_roc.plot([0, 1], [0, 1], "k--", label="Ngẫu nhiên (AUC = 0.50)", linewidth=1.2)

        for i, (name, proba) in enumerate(models_proba.items()):
            fpr, tpr, _ = roc_curve(y_true, proba)
            auc = roc_auc_score(y_true, proba)
            ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", color=palette[i % len(palette)], linewidth=2.0)

        ax_roc.set_title("ĐƯỜNG CONG ROC SO SÁNH CÁC MÔ HÌNH DỰ BÁO CHÁY RỪNG (TEST SET)", fontsize=11, fontweight="bold", pad=12)
        ax_roc.set_xlabel("Tỷ Lệ Báo Động Giả (False Positive Rate)", fontsize=10)
        ax_roc.set_ylabel("Tỷ Lệ Phát Hiện Đúng (True Positive Rate)", fontsize=10)
        ax_roc.legend(loc="lower right", frameon=True)
        ax_roc.grid(True, linestyle="--", alpha=0.6)

        roc_path = self.output_dir / "05_roc_curves_comparison.png"
        fig_roc.savefig(roc_path, dpi=300, bbox_inches="tight")
        plt.close(fig_roc)

        # 2. Precision-Recall Curves
        fig_pr, ax_pr = plt.subplots(figsize=(8, 6), dpi=300)
        base_rate = float(y_true.mean())
        ax_pr.plot([0, 1], [base_rate, base_rate], "k--", label=f"Tần suất nền (AP = {base_rate:.3f})", linewidth=1.2)

        for i, (name, proba) in enumerate(models_proba.items()):
            prec, rec, _ = precision_recall_curve(y_true, proba)
            ap = average_precision_score(y_true, proba)
            ax_pr.plot(rec, prec, label=f"{name} (PR-AUC = {ap:.3f})", color=palette[i % len(palette)], linewidth=2.0)

        ax_pr.set_title("ĐƯỜNG CONG PRECISION-RECALL (PR CURVE) TRÊN TẬP TEST ĐỘC LẬP", fontsize=11, fontweight="bold", pad=12)
        ax_pr.set_xlabel("Độ Nhạy (Recall)", fontsize=10)
        ax_pr.set_ylabel("Độ Chuẩn Xác (Precision)", fontsize=10)
        ax_pr.legend(loc="lower left", frameon=True)
        ax_pr.grid(True, linestyle="--", alpha=0.6)

        pr_path = self.output_dir / "06_pr_curves_comparison.png"
        fig_pr.savefig(pr_path, dpi=300, bbox_inches="tight")
        plt.close(fig_pr)

        print(f"[OK] Saved ROC and PR comparison curves in: {self.output_dir}")
        return roc_path, pr_path

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> Path:
        """Vẽ ma trận nhầm lẫn chuẩn hóa."""
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Không Cháy (0)", "Cháy (1)"],
                    yticklabels=["Không Cháy (0)", "Cháy (1)"], ax=ax)
        ax.set_title(f"MA TRẬN NHẦM LẪN (CONFUSION MATRIX)\n{model_name} (Test Set)", fontsize=11, fontweight="bold", pad=12)
        ax.set_ylabel("Nhãn Thực Tế (Ground Truth)")
        ax.set_xlabel("Dự Báo Mô Hình (Predicted)")

        dest = self.output_dir / f"07_confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
        fig.savefig(dest, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return dest
