"""
tests/test_modules.py
---------------------
[Cụm 7: Kiểm thử tự động]
Unit tests kiểm thử toàn bộ các cụm chức năng trong hệ thống.
"""

import sys
import unittest
import tempfile
import shutil
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.utils.checkpoint_manager import CheckpointManager
from src.analytics.preprocessing.cleaner import WildfireDataCleaner
from src.analytics.physics_fwi.fwi_engine import FWIEngine
from src.core.utils.geo_spatial import filter_by_vietnam_bounds
from src.presentation.webgis_windy.windy_satellite_map import WindySatelliteMapBuilder
from src.presentation.static_eda.static_plots import StaticPlotGenerator


class TestWildfireArchitecture(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.sample_df = pd.DataFrame({
            "latitude": [21.0285, 16.0544, 10.8231, 14.5000, 22.5000],
            "longitude": [105.8542, 108.2022, 106.6297, 108.0000, 103.5000],
            "brightness": [320.5, 340.2, 310.0, 355.0, 330.1],
            "acq_date": ["2023-03-15", "2023-04-20", "2024-02-10", "2024-03-25", "2025-04-05"],
            "acq_time": [630, 1420, 715, 1345, 600],
            "frp": [12.5, 45.2, 8.1, 62.0, 21.3],
            "daynight": ["D", "N", "D", "D", "D"],
            "sensor": ["modis", "modis", "viirs-snpp", "viirs-snpp", "modis"],
            "province": ["Hà Nội", "Đà Nẵng", "TP. Hồ Chí Minh", "Gia Lai", "Lào Cai"]
        })
        self.sample_df["acq_date"] = pd.to_datetime(self.sample_df["acq_date"])
        self.sample_df["year"] = self.sample_df["acq_date"].dt.year
        self.sample_df["month"] = self.sample_df["acq_date"].dt.month

    def tearDown(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    def test_checkpoint_manager(self):
        """Kiểm thử cơ chế Checkpoint ghi nguyên tử và phục hồi."""
        ckpt_path = self.temp_dir / "test_ckpt.json"
        mgr = CheckpointManager(ckpt_path)

        task_key = "test_sensor_2024"
        self.assertFalse(mgr.is_completed(task_key))

        mgr.mark_started(task_key, {"sensor": "viirs", "year": 2024})
        dummy_file = self.temp_dir / "test.csv"
        dummy_file.write_text("latitude,longitude\n16.0,107.0\n", encoding="utf-8")

        mgr.mark_completed(task_key, str(dummy_file), records=1, bytes_size=dummy_file.stat().st_size)
        self.assertTrue(mgr.is_completed(task_key))

        # Tải lại từ đĩa
        mgr2 = CheckpointManager(ckpt_path)
        self.assertTrue(mgr2.is_completed(task_key))
        self.assertEqual(mgr2.get_summary()["total_completed"], 1)

    def test_fwi_engine(self):
        """Kiểm thử tính toán chỉ số FWI và Cấp Cục Kiểm Lâm."""
        ffmc = FWIEngine.compute_ffmc(temp=35.0, rh=30.0, wind_kmh=20.0, rain_mm=0.0)
        self.assertGreater(ffmc, 80.0)

        isi = FWIEngine.compute_isi(ffmc=ffmc, wind_kmh=20.0)
        self.assertGreater(isi, 5.0)

        fwi = FWIEngine.compute_fwi(isi=isi, bui=40.0)
        self.assertGreater(fwi, 10.0)

        danger = FWIEngine.classify_fpd_vietnam(fwi)
        self.assertIn("code", danger)
        self.assertIn("level", danger)

    def test_windy_satellite_builder(self):
        """Kiểm thử sinh giao diện bản đồ vệ tinh kiểu Windy."""
        builder = WindySatelliteMapBuilder(self.sample_df)
        builder.output_dir = self.temp_dir

        out_html = builder.generate_html_app(max_points=50, output_filename="test_windy.html")
        self.assertTrue(out_html.exists())
        content = out_html.read_text(encoding="utf-8")
        self.assertIn("WILDFIRE RADAR", content)
        self.assertIn("leaflet", content.lower())
        self.assertIn("timeline-slider", content)
        self.assertIn("Hoàng Sa", content)

    def test_static_plotter(self):
        """Kiểm thử sinh các biểu đồ tĩnh."""
        plotter = StaticPlotGenerator(self.sample_df, output_dir=self.temp_dir)
        p1 = plotter.plot_monthly_seasonality("test_seasonality.png")
        self.assertTrue(p1.exists())
        self.assertGreater(p1.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
