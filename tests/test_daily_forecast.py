"""
tests/test_daily_forecast.py
----------------------------
Kiểm thử Pipeline dự báo rủi ro cháy rừng 7 ngày tới (Daily NWP Inference).
"""

import unittest
from pathlib import Path
from src.analytics.daily_forecast_pipeline import DailyNWPForecastPipeline
from src.core.config.settings import PROCESSED_DATA_DIR, GIS_DATA_DIR


class TestDailyForecastPipeline(unittest.TestCase):

    def setUp(self):
        self.pipeline = DailyNWPForecastPipeline()

    @unittest.skipUnless((GIS_DATA_DIR / "vietnam_provinces_63.geojson").exists(), "Cần tệp vietnam_provinces_63.geojson")
    def test_provinces_count_is_63(self):
        provinces = self.pipeline.load_provinces()
        self.assertEqual(len(provinces), 63, "Số lượng tỉnh thành phải đạt chuẩn 63 tỉnh/thành.")

    def test_sample_fwi_calculation(self):
        res = self.pipeline.compute_daily_province_fwi(
            t2m_max=35.0,
            rh_min=30.0,
            wind_kmh=20.0,
            precip_mm=0.0
        )
        self.assertIn("fwi", res)
        self.assertIn("danger_level", res)
        self.assertGreaterEqual(res["danger_level"], 1)
        self.assertLessEqual(res["danger_level"], 5)
        self.assertGreater(res["fwi"], 0.0)

    @unittest.skipUnless((PROCESSED_DATA_DIR / "forecast_vietnam_7days.json").exists(), "Cần tệp forecast_vietnam_7days.json")
    def test_output_file_exists_and_valid(self):
        out_file = PROCESSED_DATA_DIR / "forecast_vietnam_7days.json"
        self.assertTrue(out_file.exists(), "Tệp forecast_vietnam_7days.json phải tồn tại.")
        import json
        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("date", data)
        self.assertIn("provinces", data)
        self.assertEqual(len(data["provinces"]), 63)
        for target in ["Hà Tĩnh", "Gia Lai", "Cà Mau"]:
            self.assertIn(target, data["provinces"])
            p_data = data["provinces"][target]
            for field in ["t2m_max", "rh_min", "wind_speed", "fwi", "danger_level"]:
                self.assertIn(field, p_data)


if __name__ == "__main__":
    unittest.main()
