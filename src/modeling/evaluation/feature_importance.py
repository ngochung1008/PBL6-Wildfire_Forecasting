"""
src/modeling/evaluation/feature_importance.py
---------------------------------------------
[Modeling > Evaluation: Phân tích Mức độ Quan trọng của Đặc trưng]
Trích xuất và trực quan hóa Feature Importance (Gain & Split) từ mô hình cây SOTA,
giúp giải thích định lượng vai trò của các yếu tố khí tượng (T, RH, Wind)
và các chỉ số vật lý FWI trong cơ chế cháy rừng tại Việt Nam.
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from src.core.config.settings import EXPORTS_DIR


EVAL_FIGURES_DIR = EXPORTS_DIR / "modeling"
EVAL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


class FeatureImportanceVisualizer:
    """Trực quan hóa mức độ quan trọng của đặc trưng dự báo cháy rừng."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or EVAL_FIGURES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_feature_importance(
        self,
        feature_names: List[str],
        importances: np.ndarray,
        model_name: str = "LightGBM",
        top_k: int = 15
    ) -> Path:
        """Vẽ biểu đồ thanh ngang xếp hạng các đặc trưng quan trọng nhất."""
        df_imp = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values(by="importance", ascending=False).head(top_k)

        fig, ax = plt.subplots(figsize=(10, 7), dpi=300)
        palette = sns.color_palette("rocket", n_colors=len(df_imp))
        bars = ax.barh(df_imp["feature"][::-1], df_imp["importance"][::-1], color=palette[::-1], edgecolor="black", linewidth=0.6)

        ax.set_title(f"XẾP HẠNG TẦM QUAN TRỌNG CỦA CÁC ĐẶC TRƯNG (FEATURE IMPORTANCE)\nMô hình: {model_name} Wildfire Forecaster", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Mức Độ Đóng Góp (Relative Importance / Gain)", fontsize=10)
        ax.set_ylabel("Đặc Trưng Khí Quyển & Vật Lý", fontsize=10)

        # Ghi giá trị trên đầu cột
        for b in bars:
            w = b.get_width()
            ax.text(w + (df_imp["importance"].max() * 0.01), b.get_y() + b.get_height()/2., f"{w:.3f}", ha="left", va="center", fontsize=8, fontweight="bold")

        plt.tight_layout()
        dest = self.output_dir / f"08_feature_importance_{model_name.lower().replace(' ', '_')}.png"
        fig.savefig(dest, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] Saved feature importance figure: {dest}")
        return dest
