"""
src/modeling/visualization/modeling_eda.py
------------------------------------------
[Modeling > Visualization: Trực quan hóa Dữ liệu Trước & Sau Xử lý]
Tạo lập các biểu đồ khoa học chất lượng cao (300 DPI) chứng minh tính hiệu quả
của quy trình tiền xử lý, sinh mẫu âm và trích xuất đặc trưng vật lý:
1. Trước xử lý: Phân bố mẫu dương thô, độ lệch FRP, sự thiếu hụt mẫu âm (Single-class problem).
2. Sau xử lý: Phân bố cân bằng Train/Val/Test, So sánh KDE Fire vs Non-Fire, Ma trận tương quan Features.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from src.core.config.settings import EXPORTS_DIR


MODELING_FIGURES_DIR = EXPORTS_DIR / "modeling"
MODELING_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


class ModelingEDAVisualizer:
    """Tạo biểu đồ trực quan hóa khoa học Trước và Sau khi xử lý dữ liệu."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or MODELING_FIGURES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", font="sans-serif")
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    def plot_before_processing(self, raw_df: pd.DataFrame) -> Path:
        """Trực quan hóa dữ liệu thô: Vấn đề chỉ có 1 nhãn dương và độ lệch của bức xạ nhiệt FRP."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

        # Biểu đồ 1: Số điểm nhiệt thô theo năm (Chỉ có Positive y=1)
        yearly_counts = raw_df["year"].value_counts().sort_index()
        ax1 = axes[0]
        bars = ax1.bar(yearly_counts.index.astype(str), yearly_counts.values, color="#ef4444", edgecolor="black", alpha=0.85)
        ax1.set_title("1. Phân Bố Mẫu Dương Thô (NASA FIRMS Hotspots)\n[Vấn đề: 100% là nhãn y=1, thiếu mẫu âm y=0]", fontsize=12, fontweight="bold", pad=12)
        ax1.set_xlabel("Năm Thu Thập", fontsize=11)
        ax1.set_ylabel("Số lượng điểm nhiệt phát hiện", fontsize=11)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2., h + 1500, f"{int(h):,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        # Biểu đồ 2: Phân bố cực kỳ lệch của Bức xạ nhiệt FRP (Power-law / Highly Skewed)
        ax2 = axes[1]
        frp_vals = raw_df["frp"].dropna()
        frp_log = np.log1p(frp_vals[frp_vals > 0])
        sns.histplot(frp_log, bins=50, kde=True, color="#f97316", ax=ax2, edgecolor="black")
        ax2.set_title("2. Độ Lệch Cực Đoan Của Bức Xạ Nhiệt FRP\n[Phân bố đuôi dài dạng log-normal/power-law]", fontsize=12, fontweight="bold", pad=12)
        ax2.set_xlabel("Log1p(Bức xạ nhiệt FRP - MW)", fontsize=11)
        ax2.set_ylabel("Tần suất", fontsize=11)

        plt.suptitle("TRỰC QUAN HÓA DỮ LIỆU TRƯỚC XỬ LÝ (PRE-PROCESSING EDA)", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()

        dest = self.output_dir / "01_eda_before_processing.png"
        plt.savefig(dest, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[OK] Saved pre-processing figure: {dest}")
        return dest

    def plot_after_processing(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame
    ) -> Tuple[Path, Path, Path]:
        """Trực quan hóa dữ liệu sau xử lý: Cân bằng nhãn, Phân bố đặc trưng và Ma trận tương quan."""
        # 1. Biểu đồ Phân chia 3 tập Train - Val - Test cân bằng
        fig1, ax1 = plt.subplots(figsize=(10, 6), dpi=300)
        split_data = [
            {"Split": "Train (2018-2022)", "Class": "Cháy (Fire y=1)", "Count": (train_df["is_fire"] == 1).sum()},
            {"Split": "Train (2018-2022)", "Class": "Không Cháy (Non-Fire y=0)", "Count": (train_df["is_fire"] == 0).sum()},
            {"Split": "Val (2023)", "Class": "Cháy (Fire y=1)", "Count": (val_df["is_fire"] == 1).sum()},
            {"Split": "Val (2023)", "Class": "Không Cháy (Non-Fire y=0)", "Count": (val_df["is_fire"] == 0).sum()},
            {"Split": "Test (2024-2025)", "Class": "Cháy (Fire y=1)", "Count": (test_df["is_fire"] == 1).sum()},
            {"Split": "Test (2024-2025)", "Class": "Không Cháy (Non-Fire y=0)", "Count": (test_df["is_fire"] == 0).sum()}
        ]
        split_plot_df = pd.DataFrame(split_data)
        sns.barplot(data=split_plot_df, x="Split", y="Count", hue="Class", palette=["#ef4444", "#3b82f6"], ax=ax1, edgecolor="black")
        ax1.set_title("CÂN BẰNG NHÃN & PHÂN CHIA THỜI GIAN KHÔNG RÒ RỈ (TRAIN - VAL - TEST SPLIT)", fontsize=13, fontweight="bold", pad=12)
        ax1.set_ylabel("Số lượng mẫu (Samples)", fontsize=11)
        ax1.set_xlabel("Tập dữ liệu phân chia", fontsize=11)
        for p in ax1.patches:
            h = p.get_height()
            if h > 0:
                ax1.annotate(f"{int(h):,}", (p.get_x() + p.get_width() / 2., h + 300), ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        dest1 = self.output_dir / "02_splits_class_balance.png"
        fig1.savefig(dest1, dpi=300, bbox_inches="tight")
        plt.close(fig1)

        # 2. Biểu đồ Phân tách Đặc trưng Khí tượng & FWI giữa Cháy vs Không Cháy
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

        # Nhiệt độ T2m
        sns.kdeplot(data=full_df, x="temp_c", hue="is_fire", palette=["#3b82f6", "#ef4444"], common_norm=False, fill=True, alpha=0.35, ax=axes2[0, 0])
        axes2[0, 0].set_title("Nhiệt Độ Khí Quyển T2m (°C)", fontweight="bold")
        axes2[0, 0].set_xlabel("Nhiệt độ (°C)")

        # Độ ẩm tương đối RH
        sns.kdeplot(data=full_df, x="rh_pct", hue="is_fire", palette=["#3b82f6", "#ef4444"], common_norm=False, fill=True, alpha=0.35, ax=axes2[0, 1])
        axes2[0, 1].set_title("Độ Ẩm Tương Đối RH (%) [Không khí khô kích hoạt cháy]", fontweight="bold")
        axes2[0, 1].set_xlabel("Độ ẩm (%)")

        # Thâm hụt áp suất hơi nước VPD
        sns.kdeplot(data=full_df, x="vpd_kpa", hue="is_fire", palette=["#3b82f6", "#ef4444"], common_norm=False, fill=True, alpha=0.35, ax=axes2[1, 0])
        axes2[1, 0].set_title("Thâm Hụt Áp Suất Hơi Nước VPD (kPa)", fontweight="bold")
        axes2[1, 0].set_xlabel("VPD (kPa)")

        # Chỉ số Nguy cơ Cháy rừng Canada FWI
        sns.kdeplot(data=full_df, x="fwi", hue="is_fire", palette=["#3b82f6", "#ef4444"], common_norm=False, fill=True, alpha=0.35, ax=axes2[1, 1])
        axes2[1, 1].set_title("Chỉ Số Vật Lý Cháy Rừng FWI (Canadian System)", fontweight="bold")
        axes2[1, 1].set_xlabel("Chỉ số FWI")

        plt.suptitle("SO SÁNH PHÂN BỐ ĐẶC TRƯNG VẬT LÝ GIỮA CHÁY (FIRE=1) VÀ KHÔNG CHÁY (NON-FIRE=0)", fontsize=14, fontweight="bold", y=0.99)
        plt.tight_layout()
        dest2 = self.output_dir / "03_feature_separability_kde.png"
        fig2.savefig(dest2, dpi=300, bbox_inches="tight")
        plt.close(fig2)

        # 3. Ma trận Tương quan (Correlation Heatmap Matrix)
        fig3, ax3 = plt.subplots(figsize=(12, 10), dpi=300)
        corr_cols = ["temp_c", "rh_pct", "wind_speed_ms", "precip_mm", "vpd_kpa", "ffmc", "dmc", "dc", "isi", "bui", "fwi", "is_fire"]
        corr_matrix = full_df[corr_cols].corr()

        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        cmap = sns.diverging_palette(230, 20, as_cmap=True)
        sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmin=-0.8, vmax=0.8, annot=True, fmt=".2f",
                    square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax3)
        ax3.set_title("MA TRẬN TƯƠNG QUAN PEARSON (CORRELATION HEATMAP) CÁC ĐẶC TRƯNG & NHÃN CHÁY", fontsize=13, fontweight="bold", pad=12)

        plt.tight_layout()
        dest3 = self.output_dir / "04_feature_correlation_matrix.png"
        fig3.savefig(dest3, dpi=300, bbox_inches="tight")
        plt.close(fig3)

        print(f"[OK] Saved post-processing figures in: {self.output_dir}")
        return dest1, dest2, dest3
