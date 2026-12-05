"""Kiểm thử công cụ đánh giá đặc trưng và đối chiếu vụ cháy trên dữ liệu tự sinh."""

import os
# Ngăn chặn xung đột luồng OpenMP / OpenBLAS khi chạy trong môi trường Git Bash (MSYS2/MINGW64)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from ml_pipeline.scripts.evaluate_features import (
    BASELINE_GROUP,
    collinear_pairs,
    group_addition,
    split_by_time,
    univariate_scores,
)
from ml_pipeline.scripts.match_fire_events import match_events


def synthetic_table() -> pd.DataFrame:
    """Nhãn phụ thuộc vào `signal`; `noise` độc lập; `signal_copy` gần trùng `signal`."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
    cells = 40
    n = len(dates) * cells
    signal = rng.normal(size=n)
    probability = 1 / (1 + np.exp(-(2.5 * signal - 3)))
    return pd.DataFrame(
        {
            "date": np.repeat(dates.strftime("%Y-%m-%d"), cells),
            "base": rng.normal(size=n),
            "signal": signal,
            "signal_copy": signal + rng.normal(scale=0.01, size=n),
            "noise": rng.normal(size=n),
            "fire_label": rng.random(n) < probability,
        }
    ).astype({"fire_label": int})


class TestEvaluateFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_table()
        cls.train, cls.val = split_by_time(cls.df, "2023-12-31", "2024-12-31")

    def test_split_excludes_test_year(self):
        self.assertLessEqual(self.val["date"].max(), "2024-12-31")
        self.assertLessEqual(self.train["date"].max(), "2023-12-31")
        self.assertGreaterEqual(self.val["date"].min(), "2024-01-01")

    def test_signal_ranks_above_noise(self):
        scores = univariate_scores(self.val, ["noise", "signal"], "fire_label").set_index("feature")
        self.assertGreater(scores.loc["signal", "pr_auc"], scores.loc["noise", "pr_auc"])
        self.assertAlmostEqual(scores.loc["noise", "roc_auc"], 0.5, delta=0.03)

    def test_negative_direction_is_detected(self):
        val = self.val.assign(inverse=-self.val["signal"])
        scores = univariate_scores(val, ["inverse"], "fire_label").set_index("feature")
        self.assertEqual(scores.loc["inverse", "direction"], "-")
        self.assertGreater(scores.loc["inverse", "roc_auc"], 0.7)

    def test_collinear_pair_found(self):
        pairs = collinear_pairs(self.train, ["signal", "signal_copy", "noise"])
        self.assertEqual(len(pairs), 1)
        self.assertEqual({pairs.iloc[0]["a"], pairs.iloc[0]["b"]}, {"signal", "signal_copy"})

    def test_group_selection_keeps_signal_rejects_noise(self):
        groups = {BASELINE_GROUP: ["base"], "useful": ["signal"], "useless": ["noise"]}
        result = group_addition(self.train, self.val, groups, "fire_label", rounds=30).set_index("group")
        self.assertTrue(result.loc["useful", "keep"])
        self.assertFalse(result.loc["useless", "keep"])


class TestMatchEvents(unittest.TestCase):
    def setUp(self):
        self.firms = pd.DataFrame(
            {
                "latitude": [22.30, 22.31, 22.30, 10.00],
                "longitude": [103.80, 103.81, 103.80, 105.00],
                "acq_date": ["2024-02-20", "2024-02-21", "2024-06-01", "2024-02-20"],
                "rule_a": [1, 0, 1, 1],
            }
        )
        self.base = {"id": "E", "level": "A", "location_precision": "xã", "lat": 22.30, "lon": 103.80, "date_start": "2024-02-20", "date_end": "2024-02-20"}

    def test_counts_only_points_near_in_space_and_time(self):
        result = match_events([self.base], self.firms, rule_cols=("rule_a",)).iloc[0]
        self.assertEqual(result["points"], 2)
        self.assertEqual(result["rule_a_points"], 1)
        self.assertTrue(result["rule_a_detected"])

    def test_no_point_means_not_detected(self):
        event = {**self.base, "date_start": "2024-12-01", "date_end": "2024-12-02"}
        result = match_events([event], self.firms).iloc[0]
        self.assertFalse(result["detected"])

    def test_skips_events_that_cannot_be_located_precisely(self):
        skipped = [
            {**self.base, "lat": None},
            {**self.base, "level": "C"},
            {**self.base, "location_precision": "tỉnh"},
        ]
        self.assertTrue(match_events(skipped, self.firms).empty)


class TestEventRegistry(unittest.TestCase):
    def test_every_event_has_source_and_valid_dates(self):
        data = json.loads(
            (ROOT / "data" / "05_multimodal_fusion" / "events" / "fire_events_vietnam.json").read_text(encoding="utf-8")
        )
        ids = [event["id"] for event in data["events"]]
        self.assertEqual(len(ids), len(set(ids)))
        for event in data["events"]:
            self.assertTrue(event["sources"], event["id"])
            self.assertTrue(all(source.startswith("https://") for source in event["sources"]), event["id"])
            self.assertLessEqual(event["date_start"], event["date_end"], event["id"])
            self.assertIn(event["level"], data["verification_levels"], event["id"])


if __name__ == "__main__":
    unittest.main()
