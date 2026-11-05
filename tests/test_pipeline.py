"""
tests/test_pipeline.py
----------------------
[Tests: Kiểm thử toàn bộ kiến trúc phân tầng]
Unit tests kiểm thử:
- src.core.utils.checkpoint_manager
- src.analytics.preprocessing.cleaner
- src.analytics.physics_fwi.fwi_engine
- src.presentation.webgis_windy.windy_satellite_map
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
from src.presentation.webgis_windy.windy_satellite_map import WindySatelliteMapBuilder
from src.presentation.static_eda.static_plots import StaticPlotGenerator


class TestDeepWildfirePipeline(unittest.TestCase):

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

    def test_checkpoint(self):
        ckpt_path = self.temp_dir / "ckpt.json"
        mgr = CheckpointManager(ckpt_path)
        mgr.mark_started("task_1", {"year": 2024})
        dummy = self.temp_dir / "test.csv"
        dummy.write_text("latitude,longitude\n16.0,107.0\n", encoding="utf-8")
        mgr.mark_completed("task_1", str(dummy), records=1, bytes_size=dummy.stat().st_size)
        self.assertTrue(mgr.is_completed("task_1"))

    def test_fwi_engine(self):
        ffmc = FWIEngine.compute_ffmc(temp=34.0, rh=35.0, wind_kmh=18.0, rain_mm=0.0)
        isi = FWIEngine.compute_isi(ffmc=ffmc, wind_kmh=18.0)
        fwi = FWIEngine.compute_fwi(isi=isi, bui=35.0)
        self.assertGreater(fwi, 5.0)
        danger = FWIEngine.classify_fpd_vietnam(fwi)
        self.assertIn("level", danger)

    def test_windy_builder(self):
        builder = WindySatelliteMapBuilder(self.sample_df)
        builder.output_dir = self.temp_dir
        out = builder.generate_html_app(max_points=20, output_filename="windy_test.html")
        self.assertTrue(out.exists())
        self.assertGreater(out.stat().st_size, 2000)


if __name__ == "__main__":
    unittest.main()
