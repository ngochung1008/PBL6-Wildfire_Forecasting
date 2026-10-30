"""
test_crawler_and_vis.py
-----------------------
Unit and integration tests for Wildfire Forecasting system.
"""

import sys
import unittest
import tempfile
import shutil
from pathlib import Path
import pandas as pd
import numpy as np

# Setup path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.crawlers.firms_crawler import CrawlerCheckpoint, FIRMSCrawler
from src.features.fwi_calculator import FWICalculator
from src.utils.geo_utils import filter_points_by_bbox, assign_provinces_to_fire_points
from src.visualization.fire_visualizer import WildfireVisualizer
from src.core.config.settings import VIETNAM_BBOX


class TestWildfirePipeline(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp())
        self.sample_df = pd.DataFrame({
            "latitude": [21.0285, 16.0544, 10.8231, 14.5000, 22.5000],
            "longitude": [105.8542, 108.2022, 106.6297, 108.0000, 103.5000],
            "brightness": [320.5, 340.2, 310.0, 355.0, 330.1],
            "scan": [1.0, 1.1, 1.0, 1.2, 1.0],
            "track": [1.0, 1.0, 1.0, 1.1, 1.0],
            "acq_date": ["2024-03-15", "2024-04-20", "2024-02-10", "2024-03-25", "2024-04-05"],
            "acq_time": [630, 1420, 715, 1345, 600],
            "satellite": ["Aqua", "Terra", "N", "N", "Terra"],
            "instrument": ["MODIS", "MODIS", "VIIRS", "VIIRS", "MODIS"],
            "confidence": [80, 95, "n", "h", 85],
            "version": ["6.1", "6.1", "2.0", "2.0", "6.1"],
            "frp": [12.5, 45.2, 8.1, 62.0, 21.3],
            "daynight": ["D", "N", "D", "D", "D"],
            "sensor": ["modis", "modis", "viirs-snpp", "viirs-snpp", "modis"],
        })

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_checkpoint_lifecycle(self):
        """Test checkpoint saving, loading, and status tracking."""
        ckpt_path = self.test_dir / "test_ckpt.json"
        ckpt = CrawlerCheckpoint(ckpt_path)

        task_key = "vietnam_modis_2024"
        self.assertFalse(ckpt.is_completed(task_key))

        ckpt.mark_started(task_key, {"sensor": "modis", "year": 2024})
        self.assertEqual(ckpt.state["tasks"][task_key]["status"], "in_progress")

        # Create dummy file
        dummy_file = self.test_dir / "modis_2024.csv"
        dummy_file.write_text("latitude,longitude\n21.0,105.0\n", encoding="utf-8")

        ckpt.mark_completed(
            task_key=task_key,
            filepath=str(dummy_file),
            records=1,
            bytes_size=dummy_file.stat().st_size
        )

        self.assertTrue(ckpt.is_completed(task_key))
        self.assertEqual(ckpt.state["summary"]["total_completed"], 1)

        # Reload from disk
        ckpt_reloaded = CrawlerCheckpoint(ckpt_path)
        self.assertTrue(ckpt_reloaded.is_completed(task_key))

    def test_fwi_calculation(self):
        """Test Fire Weather Index and Vietnam danger level classification."""
        # Hot, dry, windy day -> High fire danger
        ffmc = FWICalculator.calculate_ffmc(temp=36.0, rh=25.0, wind=25.0, rain=0.0)
        self.assertGreater(ffmc, 80.0)

        isi = FWICalculator.calculate_isi(ffmc=ffmc, wind=25.0)
        self.assertGreater(isi, 5.0)

        fwi = FWICalculator.calculate_fwi(isi=isi, bui=40.0)
        self.assertGreater(fwi, 10.0)

        danger = FWICalculator.classify_vietnam_fire_danger(fwi)
        self.assertIn("level", danger)
        self.assertIn("code", danger)
        self.assertIn(danger["level"], [1, 2, 3, 4, 5])

    def test_geo_utils_filtering(self):
        """Test bounding box filtering."""
        filtered = filter_points_by_bbox(self.sample_df, VIETNAM_BBOX)
        self.assertEqual(len(filtered), len(self.sample_df))

        # Test point outside
        outside_df = pd.DataFrame({"latitude": [50.0], "longitude": [10.0]})
        filtered_out = filter_points_by_bbox(outside_df, VIETNAM_BBOX)
        self.assertEqual(len(filtered_out), 0)

    def test_visualization_generation(self):
        """Test generating static plots and interactive map."""
        vis = WildfireVisualizer(self.sample_df)

        fig_path = self.test_dir / "seasonality.png"
        vis.plot_monthly_seasonality(fig_path)
        self.assertTrue(fig_path.exists())
        self.assertGreater(fig_path.stat().st_size, 1000)

        map_path = self.test_dir / "test_map.html"
        vis.generate_interactive_map(max_points=100, save_path=map_path)
        self.assertTrue(map_path.exists())
        self.assertGreater(map_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
