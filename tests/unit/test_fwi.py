"""Kiểm tra hành vi vật lý của hệ thống FWI và đặc trưng tích lũy."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml_pipeline.core.physics import fwi
from ml_pipeline.core.physics.weather_utils import rolling_past, vpd_kpa


def run(days, temp, rh, wind, rain, month=3):
    state = fwi.FWIState.initial(1)
    out = None
    for _ in range(days):
        state, out = fwi.step(state, np.array([temp]), np.array([rh]), np.array([wind]), np.array([rain]), month)
    return {k: float(v[0]) for k, v in out.items()}


class TestFWI(unittest.TestCase):
    def test_reference_first_day(self):
        # Ngày đầu trong bộ dữ liệu mẫu của Van Wagner & Pickett (1985): T=17, RH=42, gió=25, mưa=0, tháng 4, FFMC khoảng 87,7
        state = fwi.FWIState.initial(1)
        _, out = fwi.step(state, np.array([17.0]), np.array([42.0]), np.array([25.0]), np.array([0.0]), 4)
        self.assertAlmostEqual(float(out["ffmc"][0]), 87.7, delta=0.3)

    def test_hot_dry_is_more_dangerous_than_wet(self):
        dry = run(20, 35, 25, 15, 0)
        wet = run(20, 25, 90, 15, 20)
        for key in ("ffmc", "dmc", "dc", "isi", "bui", "fwi"):
            self.assertGreater(dry[key], wet[key], key)

    def test_rain_lowers_codes(self):
        state = fwi.FWIState.initial(1)
        for _ in range(15):
            state, _ = fwi.step(state, np.array([33.0]), np.array([30.0]), np.array([10.0]), np.array([0.0]), 3)
        before = state
        after, _ = fwi.step(state, np.array([25.0]), np.array([90.0]), np.array([10.0]), np.array([40.0]), 3)
        self.assertLess(float(after.ffmc[0]), float(before.ffmc[0]))
        self.assertLess(float(after.dmc[0]), float(before.dmc[0]))
        self.assertLess(float(after.dc[0]), float(before.dc[0]))

    def test_no_nan_at_extremes(self):
        state = fwi.FWIState.initial(3)
        temp, rh, wind = np.array([0.0, 45.0, 20.0]), np.array([100.0, 2.0, 50.0]), np.array([0.0, 80.0, 5.0])
        for rain in (0.0, 200.0, 0.0):
            state, out = fwi.step(state, temp, rh, wind, np.full(3, rain), 1)
            for key, value in out.items():
                self.assertTrue(np.all(np.isfinite(value)), key)


class TestFeatures(unittest.TestCase):
    def test_rolling_is_nan_until_enough_days(self):
        history = [np.array([1.0, 2.0])] * 3
        self.assertTrue(np.all(np.isnan(rolling_past(history, 7))))
        np.testing.assert_allclose(rolling_past(history, 3), [3.0, 6.0])

    def test_rolling_propagates_missing_day(self):
        history = [np.array([1.0]), np.array([np.nan]), np.array([1.0])]
        self.assertTrue(np.isnan(rolling_past(history, 3)[0]))

    def test_rolling_fills_short_gap_from_mean(self):
        history = [np.array([2.0])] * 9 + [np.array([np.nan])]
        np.testing.assert_allclose(rolling_past(history, 10), [20.0])

    def test_vpd(self):
        self.assertAlmostEqual(float(vpd_kpa(np.array([30.0]), np.array([100.0]))[0]), 0.0, places=6)
        self.assertAlmostEqual(float(vpd_kpa(np.array([30.0]), np.array([50.0]))[0]), 2.12, delta=0.03)


if __name__ == "__main__":
    unittest.main()
