"""
fire_visualizer.py
------------------
Comprehensive visualization module for Wildfire Hotspots and Danger Forecasting:
1. Publication-ready scientific plots (Matplotlib & Seaborn):
   - Monthly fire seasonality (peak dry season analysis)
   - Spatial distribution with Fire Radiative Power (FRP)
   - Sensor comparison (VIIRS 375m vs MODIS 1km)
   - Top provinces ranking by wildfire incidence
2. Interactive WebGIS Map (Folium / Leaflet):
   - Interactive clustering and heatmaps
   - Dark mode satellite styling
   - Island sovereignty and provincial boundaries
"""

import os
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import MarkerCluster, HeatMap

from src.core.config.settings import OUTPUTS_DIR, VIETNAM_BBOX
from src.utils.geo_utils import load_vietnam_provinces, assign_provinces_to_fire_points, VIETNAM_SOVEREIGN_ISLANDS

# Set clean aesthetic styling
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300
sns.set_theme(style="whitegrid")

FIG_DIR = OUTPUTS_DIR / "figures"
MAP_DIR = OUTPUTS_DIR / "maps"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MAP_DIR.mkdir(parents=True, exist_ok=True)


class WildfireVisualizer:
    """
    Visualizer class for analyzing and charting wildfire hotspot data.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._prepare_data()

    def _prepare_data(self):
        if self.df.empty:
            return

        # Ensure acq_date is datetime
        if not pd.api.types.is_datetime64_any_dtype(self.df["acq_date"]):
            self.df["acq_date"] = pd.to_datetime(self.df["acq_date"])

        if "month" not in self.df.columns:
            self.df["month"] = self.df["acq_date"].dt.month
        if "year" not in self.df.columns:
            self.df["year"] = self.df["acq_date"].dt.year

        # Clean FRP
        if "frp" in self.df.columns:
            self.df["frp"] = pd.to_numeric(self.df["frp"], errors="coerce").fillna(0.0)

        # Attach provinces if not already present
        if "province" not in self.df.columns:
            self.df = assign_provinces_to_fire_points(self.df)

    def plot_monthly_seasonality(self, save_path: Optional[Path] = None) -> Path:
        """
        Plot monthly fire count across years illustrating the Vietnam dry season peak (Feb - May).
        """
        save_path = save_path or (FIG_DIR / "01_monthly_fire_seasonality_vietnam.png")
        if self.df.empty:
            print("[!] Empty dataset, skipping seasonality plot.")
            return save_path

        fig, ax = plt.subplots(figsize=(12, 6))

        # Group by year and month
        monthly_counts = self.df.groupby(["year", "month"]).size().reset_index(name="count")

        palette = sns.color_palette("rocket", n_colors=monthly_counts["year"].nunique())
        sns.barplot(
            data=monthly_counts,
            x="month",
            y="count",
            hue="year",
            palette=palette,
            ax=ax,
            edgecolor="black",
            linewidth=0.5
        )

        ax.set_title("Chu Kỳ Mùa Cháy Rừng Tại Việt Nam Theo Tháng (NASA FIRMS Hotspots)", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Tháng trong năm", fontsize=12, labelpad=10)
        ax.set_ylabel("Số lượng điểm nhiệt phát hiện (Hotspots)", fontsize=12, labelpad=10)
        ax.legend(title="Năm", title_fontsize="11", loc="upper right")

        # Highlight critical dry season (Feb - May)
        ax.axvspan(0.5, 4.5, color="red", alpha=0.12, label="Mùa khô cao điểm (Tây Bắc & Tây Nguyên)")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles, labels=labels, loc="upper right")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved seasonality figure: {save_path}")
        return save_path

    def plot_sensor_comparison(self, save_path: Optional[Path] = None) -> Path:
        """
        Compare VIIRS (375m) and MODIS (1km) sensor characteristics.
        """
        save_path = save_path or (FIG_DIR / "02_sensor_comparison_viirs_vs_modis.png")
        if self.df.empty or "sensor" not in self.df.columns:
            return save_path

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # 1. Total detection by sensor and day/night
        if "daynight" in self.df.columns:
            sns.countplot(
                data=self.df,
                x="sensor",
                hue="daynight",
                palette={"D": "#F39C12", "N": "#2C3E50"},
                ax=ax1,
                edgecolor="black"
            )
            ax1.set_title("Số Lượng Điểm Cháy Ngày (D) vs Đêm (N)", fontsize=12, fontweight="bold")
            ax1.set_xlabel("Cảm biến vệ tinh", fontsize=11)
            ax1.set_ylabel("Số lượng phát hiện", fontsize=11)
            ax1.legend(title="Thời điểm", labels=["Ban ngày (Day)", "Ban đêm (Night)"])

        # 2. FRP distribution comparison (log scale)
        if "frp" in self.df.columns:
            sns.boxplot(
                data=self.df[self.df["frp"] > 0],
                x="sensor",
                y="frp",
                palette="Set2",
                ax=ax2
            )
            ax2.set_yscale("log")
            ax2.set_title("Phân Phối Năng Lượng Bức Xạ Cháy (FRP - Megawatts)", fontsize=12, fontweight="bold")
            ax2.set_xlabel("Cảm biến vệ tinh", fontsize=11)
            ax2.set_ylabel("Fire Radiative Power (MW) [Log Scale]", fontsize=11)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved sensor comparison figure: {save_path}")
        return save_path

    def plot_top_provinces(self, top_n: int = 15, save_path: Optional[Path] = None) -> Path:
        """
        Plot top provinces ranking by wildfire incidence.
        """
        save_path = save_path or (FIG_DIR / "03_top_provinces_wildfire_risk.png")
        if self.df.empty or "province" not in self.df.columns:
            return save_path

        filtered_df = self.df[~self.df["province"].isin(["Unknown", "Vùng biển / Biên giới"])]
        if filtered_df.empty:
            filtered_df = self.df

        top_provs = filtered_df["province"].value_counts().head(top_n).reset_index()
        top_provs.columns = ["province", "count"]

        fig, ax = plt.subplots(figsize=(12, 7))
        palette = sns.color_palette("YlOrRd_r", n_colors=top_n)

        sns.barplot(
            data=top_provs,
            y="province",
            x="count",
            palette=palette,
            ax=ax,
            edgecolor="black",
            linewidth=0.5
        )

        ax.set_title(f"Top {top_n} Tỉnh/Thành Có Mật Độ Điểm Cháy Cao Nhất Việt Nam", fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel("Tổng số điểm nhiệt vệ tinh ghi nhận", fontsize=12, labelpad=10)
        ax.set_ylabel("Tỉnh / Thành phố", fontsize=12)

        for i, v in enumerate(top_provs["count"]):
            ax.text(v + (top_provs["count"].max() * 0.01), i, f"{v:,}", va="center", fontsize=10, fontweight="bold")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved top provinces figure: {save_path}")
        return save_path

    def plot_spatial_density(self, save_path: Optional[Path] = None) -> Path:
        """
        Plot spatial map of fire hotspots across Vietnam coordinates.
        """
        save_path = save_path or (FIG_DIR / "04_spatial_density_vietnam.png")
        if self.df.empty:
            return save_path

        fig, ax = plt.subplots(figsize=(8, 12))

        # Plot background provinces if available
        provinces_gdf = load_vietnam_provinces()
        if not provinces_gdf.empty:
            provinces_gdf.plot(ax=ax, color="#F0F3F4", edgecolor="#BDC3C7", linewidth=0.7)

        # Sample for plotting if too large
        sample_df = self.df.sample(n=min(len(self.df), 25000), random_state=42) if len(self.df) > 25000 else self.df

        scatter = ax.scatter(
            sample_df["longitude"],
            sample_df["latitude"],
            c=np.log1p(sample_df["frp"]),
            cmap="hot_r",
            s=8,
            alpha=0.6,
            edgecolors="none"
        )

        cbar = plt.colorbar(scatter, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label("Log(1 + Fire Radiative Power [MW])", fontsize=11)

        ax.set_xlim(101.5, 110.5)
        ax.set_ylim(8.0, 24.0)
        ax.set_title("Bản Đồ Mật Độ Điểm Nhiệt Cháy Rừng Tại Việt Nam\n(NASA FIRMS VIIRS & MODIS)", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Kinh độ (°E)", fontsize=11)
        ax.set_ylabel("Vĩ độ (°N)", fontsize=11)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close(fig)
        print(f"[OK] Saved spatial density figure: {save_path}")
        return save_path

    def generate_interactive_map(
        self,
        max_points: int = 5000,
        save_path: Optional[Path] = None
    ) -> Path:
        """
        Generate an interactive Leaflet/Folium HTML map with clustering and heatmap layers.
        """
        save_path = save_path or (MAP_DIR / "vietnam_wildfire_map.html")
        if self.df.empty:
            return save_path

        print(f"[*] Generating interactive WebGIS map with up to {max_points:,} points...")

        # Center on Vietnam
        center_lat = 16.0
        center_lon = 106.5
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=6,
            tiles="OpenStreetMap",
            control_scale=True
        )

        # Add Google Satellite as alternate tile
        folium.TileLayer(
            tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
            attr="Google Satellite",
            name="Google Satellite Hybrid",
        ).add_to(m)

        # 1. Heatmap layer
        sample_df = self.df.sample(n=min(len(self.df), max_points), random_state=42) if len(self.df) > max_points else self.df
        heat_data = [[row["latitude"], row["longitude"], float(np.clip(row.get("frp", 1.0), 1.0, 50.0))] for _, row in sample_df.iterrows()]
        heat_layer = HeatMap(
            heat_data,
            name="Mật Độ Nhiệt (Heatmap)",
            min_opacity=0.3,
            radius=14,
            blur=12,
            gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1: "red"}
        )
        heat_layer.add_to(m)

        # 2. Clustered Hotspot Markers
        marker_cluster = MarkerCluster(name="Cụm Điểm Cháy (Hotspot Clusters)").add_to(m)

        # Display sample for performance
        display_sample = sample_df.head(1500)
        for _, row in display_sample.iterrows():
            lat = row["latitude"]
            lon = row["longitude"]
            frp = row.get("frp", 0.0)
            date_str = str(row.get("acq_date", ""))[:10]
            time_str = f"{int(row.get('acq_time', 0)):04d}" if pd.notnull(row.get("acq_time")) else "N/A"
            sensor = row.get("sensor", "FIRMS")
            province = row.get("province", "N/A")
            bright = row.get("brightness_temp", "N/A")

            # Color by FRP
            if frp > 25:
                color = "red"
            elif frp > 10:
                color = "orange"
            else:
                color = "yellow"

            popup_html = f"""
            <div style="font-family: Arial; font-size: 12px; width: 220px;">
                <h4 style="margin: 0 0 6px 0; color: #D90429;">Điểm Nhiệt Cháy Rừng</h4>
                <b>Tỉnh/Thành:</b> {province}<br>
                <b>Tọa độ:</b> {lat:.4f}°N, {lon:.4f}°E<br>
                <b>Thời gian:</b> {date_str} {time_str} UTC<br>
                <b>Cảm biến:</b> {sensor.upper()}<br>
                <b>Bức xạ cháy (FRP):</b> {frp:.2f} MW<br>
                <b>Nhiệt độ sáng:</b> {bright} K
            </div>
            """

            folium.CircleMarker(
                location=[lat, lon],
                radius=4,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.8,
                popup=folium.Popup(popup_html, max_width=250),
            ).add_to(marker_cluster)

        # Sovereign islands markers
        for island_id, info in VIETNAM_SOVEREIGN_ISLANDS.items():
            bbox = info["bbox"]
            center = [(bbox[1] + bbox[3]) / 2, (bbox[0] + bbox[2]) / 2]
            folium.Marker(
                location=center,
                icon=folium.Icon(color="red", icon="flag"),
                popup=f"<b>{info['name']}</b><br>{info['administrative']}<br><i>Chủ quyền Việt Nam</i>"
            ).add_to(m)

        folium.LayerControl(collapsed=False).add_to(m)
        m.save(str(save_path))
        print(f"[OK] Saved interactive WebGIS map: {save_path}")
        return save_path

    def run_full_visualization_suite(self) -> dict:
        """Run all visualizations and return paths."""
        results = {}
        results["seasonality"] = self.plot_monthly_seasonality()
        results["sensor"] = self.plot_sensor_comparison()
        results["top_provinces"] = self.plot_top_provinces()
        results["spatial"] = self.plot_spatial_density()
        results["map_html"] = self.generate_interactive_map()
        return results
