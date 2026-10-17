"""
visualization/static_plots.py
-----------------------------
[Cụm 4: Trực quan hóa & Đồ thị]
Sinh các biểu đồ phân tích thống kê khoa học chất lượng cao (300 DPI)
cho dữ liệu điểm nhiệt vệ tinh nhiều năm:
1. Chu kỳ mùa vụ theo tháng (Seasonality)
2. So sánh đặc trưng cảm biến VIIRS vs MODIS
3. Xếp hạng Top tỉnh thành có số điểm nhiệt cao nhất
4. Bản đồ mật độ bức xạ nhiệt toàn quốc
5. Xu hướng biến thiên hỏa hoạn qua các năm (Yearly Trend 2012 - 2025)
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.core.config.settings import FIGURES_DIR
from src.core.utils.geo_spatial import load_provinces_gdf

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300
sns.set_theme(style="whitegrid")


class StaticPlotGenerator:
    """Trình tạo biểu đồ tĩnh phục vụ báo cáo khoa học và luận văn."""

    def __init__(self, df: pd.DataFrame, output_dir: Optional[Path] = None):
        self.df = df.copy()
        self.output_dir = output_dir or FIGURES_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_yearly_trend(self, save_filename: str = "00_yearly_fire_trend_2012_2025.png") -> Path:
        """Đồ thị đường xu hướng biến động số vụ cháy rừng qua các năm."""
        dest = self.output_dir / save_filename
        if self.df.empty:
            return dest

        fig, ax = plt.subplots(figsize=(12, 5))
        yearly = self.df.groupby("year").size().reset_index(name="count")

        sns.lineplot(data=yearly, x="year", y="count", marker="o", color="#ef4444", linewidth=2.5, ax=ax)
        ax.fill_between(yearly["year"], yearly["count"], color="#ef4444", alpha=0.15)

        ax.set_title("Xu Hướng Biến Thiên Số Lượng Điểm Nhiệt Cháy Rừng Tại Việt Nam (2012 - 2025)", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Năm quan sát vệ tinh", fontsize=11)
        ax.set_ylabel("Tổng số điểm nhiệt (Hotspots)", fontsize=11)
        ax.set_xticks(yearly["year"])

        for _, r in yearly.iterrows():
            ax.text(r["year"], r["count"] + (yearly["count"].max() * 0.02), f"{r['count']:,}", ha="center", fontsize=9, fontweight="bold")

        plt.tight_layout()
        plt.savefig(dest, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved yearly trend figure: {dest}")
        return dest

    def plot_monthly_seasonality(self, save_filename: str = "01_monthly_fire_seasonality_vietnam.png") -> Path:
        """Đồ thị phân bố điểm cháy theo 12 tháng thể hiện đỉnh mùa khô (Tháng 2 - Tháng 5)."""
        dest = self.output_dir / save_filename
        if self.df.empty:
            return dest

        fig, ax = plt.subplots(figsize=(12, 5))
        monthly = self.df.groupby("month").size().reset_index(name="count")

        palette = sns.color_palette("YlOrRd", n_colors=len(monthly))
        sns.barplot(data=monthly, x="month", y="count", palette=palette, ax=ax, edgecolor="black", linewidth=0.5)

        ax.set_title("Chu Kỳ Mùa Cháy Rừng Tại Việt Nam Theo 12 Tháng (NASA FIRMS Hotspots)", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Tháng trong năm", fontsize=11)
        ax.set_ylabel("Số lượng điểm nhiệt phát hiện", fontsize=11)

        # Tô sáng mùa khô cao điểm (Tháng 2 đến Tháng 5)
        ax.axvspan(0.5, 4.5, color="red", alpha=0.1, label="Mùa khô cao điểm (Tây Bắc & Tây Nguyên)")
        ax.legend(loc="upper right")

        plt.tight_layout()
        plt.savefig(dest, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved monthly seasonality figure: {dest}")
        return dest

    def plot_top_provinces(self, top_n: int = 15, save_filename: str = "03_top_provinces_wildfire_risk.png") -> Path:
        """Biểu đồ thanh xếp hạng Top các tỉnh có nguy cơ cao nhất."""
        dest = self.output_dir / save_filename
        if self.df.empty or "province" not in self.df.columns:
            return dest

        filtered = self.df[~self.df["province"].isin(["Unknown", "Vùng biển / Biên giới"])]
        if filtered.empty:
            filtered = self.df

        top_provs = filtered["province"].value_counts().head(top_n).reset_index()
        top_provs.columns = ["province", "count"]

        fig, ax = plt.subplots(figsize=(12, 6))
        palette = sns.color_palette("YlOrRd_r", n_colors=top_n)

        sns.barplot(data=top_provs, y="province", x="count", palette=palette, ax=ax, edgecolor="black", linewidth=0.5)
        ax.set_title(f"Top {top_n} Tỉnh/Thành Có Số Điểm Nhiệt Vệ Tinh Cao Nhất Việt Nam", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Tổng số điểm nhiệt vệ tinh ghi nhận", fontsize=11)
        ax.set_ylabel("Tỉnh / Thành phố", fontsize=11)

        for i, v in enumerate(top_provs["count"]):
            ax.text(v + (top_provs["count"].max() * 0.01), i, f"{v:,}", va="center", fontsize=9, fontweight="bold")

        plt.tight_layout()
        plt.savefig(dest, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved top provinces figure: {dest}")
        return dest

    def plot_spatial_density(self, save_filename: str = "04_spatial_density_vietnam.png") -> Path:
        """Bản đồ mật độ điểm nhiệt trên tọa độ địa lý Việt Nam."""
        dest = self.output_dir / save_filename
        if self.df.empty:
            return dest

        fig, ax = plt.subplots(figsize=(8, 12))
        provinces_gdf = load_provinces_gdf()
        if not provinces_gdf.empty:
            provinces_gdf.plot(ax=ax, color="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.7)

        sample_df = self.df.sample(n=min(len(self.df), 35000), random_state=42) if len(self.df) > 35000 else self.df

        scatter = ax.scatter(
            sample_df["longitude"],
            sample_df["latitude"],
            c=np.log1p(sample_df["frp"]),
            cmap="hot_r",
            s=6,
            alpha=0.6,
            edgecolors="none"
        )

        cbar = plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label("Log(1 + Bức xạ cháy FRP [MW])", fontsize=10)

        ax.set_xlim(101.5, 110.5)
        ax.set_ylim(8.0, 24.0)
        ax.set_title("Bản Đồ Mật Độ Điểm Nhiệt Cháy Rừng Tại Việt Nam\n(NASA FIRMS VIIRS & MODIS)", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Kinh độ (°E)", fontsize=10)
        ax.set_ylabel("Vĩ độ (°N)", fontsize=10)

        plt.tight_layout()
        plt.savefig(dest, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved spatial density figure: {dest}")
        return dest

    def generate_all(self) -> dict:
        """Tạo tất cả biểu đồ và trả về danh sách đường dẫn file."""
        return {
            "yearly_trend": self.plot_yearly_trend(),
            "monthly_seasonality": self.plot_monthly_seasonality(),
            "top_provinces": self.plot_top_provinces(),
            "spatial_density": self.plot_spatial_density(),
        }
