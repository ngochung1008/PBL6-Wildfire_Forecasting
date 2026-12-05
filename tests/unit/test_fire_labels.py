"""Kiểm tra quy tắc gán nhãn trên dữ liệu tự sinh."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml_pipeline.sync.build_fire_labels import assign_cells, is_forest_fire, make_labels


class TestLabels(unittest.TestCase):
    def test_grid_id_matches_grid_rounding(self):
        table = pd.DataFrame({"lat": [22.312], "lon": [103.815]})
        self.assertEqual(assign_cells(table).iloc[0]["grid_id"], "VN_025_2225_10375")

    def test_forest_rule(self):
        table = pd.DataFrame(
            {
                "wc_class": [10, 40, 40, 10],
                "forest_pixels_3x3": [1, 3, 1, 2],
                "crop_urban_pixels_3x3": [0, 2, 8, 7],
            }
        )
        self.assertEqual(is_forest_fire(table).tolist(), [True, True, False, False])

    def test_label_issue_date_is_day_before_fire(self):
        table = pd.DataFrame(
            {
                "fire_ID": [1, 2, 3, 4],
                "grid_id": ["A", "A", "A", "B"],
                "start_date": pd.to_datetime(["2024-03-10", "2024-03-10", "2024-03-12", "2024-03-10"]),
                "in_forest_grid": [True, True, True, False],
                "forest_fire": [True, True, False, True],
            }
        )
        labels = make_labels(table)
        self.assertEqual(len(labels), 1)
        row = labels.iloc[0]
        self.assertEqual((row["grid_id"], row["date"], row["n_fires"]), ("A", "2024-03-09", 2))


if __name__ == "__main__":
    unittest.main()
