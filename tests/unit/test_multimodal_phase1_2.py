"""Kiểm thử đơn vị cho Kiến trúc Đa Mô Hình Giai đoạn 1 & Giai đoạn 2."""

from __future__ import annotations

import struct
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from services.api.services.forecast.live_weather import FWIEngine, get_live_openmeteo_forecast, get_vn_today_str
from ml_pipeline.core.config.settings import GRID_GEOJSON_PATH, VIETNAM_FOREST_ECOREGIONS
from ml_pipeline.core.constants import CONFIRMED_NEGATIVE_SOURCES
from ml_pipeline.core.schemas.multimodal_schema import (
    FUSION_FEATURE_COLUMNS,
    validate_multimodal_df,
)
from ml_pipeline.ingestion.himawari_hsd import (
    calibrate_hsd_to_physical,
    geos_latlon_to_global_pixel,
    parse_hsd_bytes,
)
from ml_pipeline.sync.temporal_aligner import (
    assign_causal_issue_date,
    assign_vietnam_grid_id,
    load_grid_metadata,
    snap_to_10m_slot_utc,
    sync_multimodal_to_grid_10m,
    utc_to_ict,
)
from ml_pipeline.models.forest_seg.crawl_sentinel2_worldcover import (
    build_region_sampling_points,
    worldcover_tile_name,
)
from ml_pipeline.models.smoke_det.crawl_smoke_datasets import (
    estimate_solar_elevation_deg,
    parse_figlib_index_html,
    parse_figlib_sequence_frames,
    prepare_fasdd_dataset,
)
from ml_pipeline.sync.build_cross_verified_labels import (
    aggregate_clean_thermal_pixels,
    apply_three_condition_verification,
    flag_confirmed_negative_pixels,
)


def _make_synthetic_hsd_bytes(band_num: int, first_line: int, ncol: int = 5500, nline: int = 550, dn_fill: int = 15636) -> bytes:
    """Dựng buffer JMA HSD tối thiểu đúng chuẩn 11 khối + payload uint16 để kiểm thử offline."""
    lens = [282, 50, 127, 139, 147, 259, 47, 47, 47, 47, 256]
    total_hdr_len = sum(lens)
    blocks = [bytearray(l) for l in lens]
    for i, blen in enumerate(lens, start=1):
        struct.pack_into("<BH", blocks[i - 1], 0, i, blen)

    # Block 1
    blocks[0][6:16] = b"Himawari-9"
    struct.pack_into("<II", blocks[0], 70, total_hdr_len, ncol * nline * 2)
    # Block 2
    struct.pack_into("<HHH", blocks[1], 3, 16, ncol, nline)
    # Block 3: GEOS R20 (2km)
    struct.pack_into("<dIIffddd", blocks[2], 3, 140.7, 20466275, 20466275, 2750.5, 2750.5, 42164.0, 6378.137, 6356.7523)
    # Block 5: Calibration
    if band_num == 7:
        struct.pack_into(
            "<HdHHHdd6d",
            blocks[4],
            3,
            7,
            3.8289,
            14,
            65535,
            65534,
            -0.000739381908147643,
            12.088894198221782,
            -0.462794,
            1.001433,
            -1e-6,
            0.462158,
            0.99857,
            1e-6,
        )
    else:
        struct.pack_into(
            "<HdHHHdd6d",
            blocks[4],
            3,
            1,
            0.4706,
            11,
            65535,
            65534,
            0.3,
            -6.0,
            0.002,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
    # Block 7: Segment info
    struct.pack_into("<BBH", blocks[6], 3, 10, 4 if first_line == 1651 else 5, first_line)

    # Dùng 4x4 nhỏ chỉ phần slice kiểm thử parse_hsd_bytes nhanh hoặc full shape khi test
    payload = np.full((nline, ncol), dn_fill, dtype="<u2").tobytes()
    return b"".join(bytes(b) for b in blocks) + payload


class TestMultiModalPhase1And2(unittest.TestCase):
    """Kiểm thử đồng bộ thời gian, Himawari HSD, crawl helpers & cross-verified labels."""

    def test_preserved_open_meteo_client_importable(self) -> None:
        self.assertTrue(callable(get_live_openmeteo_forecast))
        self.assertRegex(get_vn_today_str(), r"^\d{4}-\d{2}-\d{2}$")
        self.assertGreater(FWIEngine.compute_ffmc(85.0, 32.0, 35.0, 15.0, 0.0), 85.0)

    def test_460_vietnam_grid_assignment_exact(self) -> None:
        g = load_grid_metadata(GRID_GEOJSON_PATH)
        assigned = assign_vietnam_grid_id(g["lat_center"].values, g["lon_center"].values)
        self.assertEqual((assigned == g["grid_id"].values).sum(), 460)
        # Điểm ngoài lãnh thổ (giữa Biển Đông / Bắc Kinh) -> None
        outside = assign_vietnam_grid_id([39.9, 0.0], [116.4, 105.0])
        self.assertIsNone(outside[0])
        self.assertIsNone(outside[1])

    def test_10m_snap_and_causal_issue_date_cutoff(self) -> None:
        # 09:00 UTC == 16:00 ICT (đúng ngưỡng -> thuộc issue_date 2025-03-10)
        # 09:05 UTC -> làm tròn xuống 09:00 UTC == 16:00 ICT -> 2025-03-10
        # 09:10 UTC == 16:10 ICT (vượt cutoff -> đẩy sang issue_date 2025-03-11 chống rò rỉ)
        ts = pd.to_datetime(
            ["2025-03-10T09:00:00Z", "2025-03-10T09:05:30Z", "2025-03-10T09:10:00Z"],
            utc=True,
        )
        snapped = snap_to_10m_slot_utc(ts)
        self.assertEqual(snapped[1], pd.Timestamp("2025-03-10T09:00:00Z"))
        ict = utc_to_ict(snapped)
        self.assertEqual(ict[0].hour, 16)
        issue_dates = assign_causal_issue_date(snapped, cutoff_hour_ict=16)
        self.assertEqual(issue_dates.tolist(), ["2025-03-10", "2025-03-10", "2025-03-11"])

    def test_sync_multimodal_schema_and_interaction_features(self) -> None:
        forest_df = validate_multimodal_df(
            pd.DataFrame(
                [
                    {
                        "grid_id": "VN_025_1200_10700",
                        "ecoregion": "tay_nguyen",
                        "forest_mask_ratio": 0.75,
                        "tree_cover_10_ratio": 0.75,
                        "mangrove_95_ratio": 0.0,
                        "is_forest_eligible": True,
                        "pixel_count": 1000,
                        "model_version": "test",
                        "updated_at_utc": pd.Timestamp("2025-03-10T09:00:00Z"),
                    },
                    {
                        "grid_id": "VN_025_1075_10650",
                        "ecoregion": "dong_nam_bo",
                        "forest_mask_ratio": 0.05,
                        "tree_cover_10_ratio": 0.05,
                        "mangrove_95_ratio": 0.0,
                        "is_forest_eligible": False,
                        "pixel_count": 1000,
                        "model_version": "test",
                        "updated_at_utc": pd.Timestamp("2025-03-10T09:00:00Z"),
                    },
                ]
            ),
            "forest_mask_grid",
        )
        weather_df = pd.DataFrame(
            [
                {"grid_id": "VN_025_1200_10700", "issue_date": "2025-03-10", "weather_risk_prob": 0.80},
                {"grid_id": "VN_025_1075_10650", "issue_date": "2025-03-10", "weather_risk_prob": 0.60},
            ]
        )
        synced = sync_multimodal_to_grid_10m(
            forest_mask_df=forest_df,
            weather_daily_df=weather_df,
            target_slot_utc="2025-03-10T09:00:00Z",
        )
        for col in FUSION_FEATURE_COLUMNS:
            self.assertIn(col, synced.columns)
        self.assertTrue(bool(synced.loc[synced["grid_id"] == "VN_025_1200_10700", "spatial_veto_passed"].iloc[0]))
        self.assertFalse(bool(synced.loc[synced["grid_id"] == "VN_025_1075_10650", "spatial_veto_passed"].iloc[0]))

    def test_himawari_hsd_geos_projection_and_planck_calibration(self) -> None:
        raw_b07 = _make_synthetic_hsd_bytes(band_num=7, first_line=1651, ncol=20, nline=20, dn_fill=15636)
        parsed = parse_hsd_bytes(raw_b07)
        self.assertEqual(parsed["sat_name"], "Himawari-9")
        self.assertEqual(parsed["band_num"], 7)

        tb = calibrate_hsd_to_physical(parsed)
        # DN=15636 cho B07 tương ứng ~300 K
        self.assertTrue(295.0 < float(tb[0, 0]) < 305.0, f"Unexpected Tb={tb[0, 0]}")

        # Hà Nội (21.03°N, 105.85°E) rơi vào mảnh S0410 (1651..2200)
        # Cà Mau (8.75°N, 105.00°E) cực Nam Việt Nam rơi vào mảnh S0510 (2201..2750)
        cols, lines, vis = geos_latlon_to_global_pixel(
            np.array([21.03, 8.75]),
            np.array([105.85, 105.00]),
            parsed,
        )
        self.assertTrue(bool(vis.all()))
        self.assertTrue(1651 <= int(lines[0]) <= 2200, f"Hanoi line={lines[0]}")
        self.assertTrue(2201 <= int(lines[1]) <= 2750, f"CaMau line={lines[1]}")
        self.assertLess(cols[0], 2750)

    def test_model1_ecoregions_and_worldcover_tile_names(self) -> None:
        self.assertEqual(worldcover_tile_name(21.03, 105.85), "N21E105")
        self.assertEqual(worldcover_tile_name(12.67, 108.05), "N12E108")
        pts = build_region_sampling_points(points_per_region=2)
        self.assertEqual(len(pts), len(VIETNAM_FOREST_ECOREGIONS) * 2)

    def test_model2_figlib_parser_solar_gate_and_fasdd_yaml(self) -> None:
        sample_idx = '<a href="?C=N">Sort</a><a href="20190704_FIRE/">20190704_FIRE/</a>'
        seqs = parse_figlib_index_html(sample_idx)
        self.assertEqual(len(seqs), 1)
        self.assertEqual(seqs[0]["sequence_id"], "20190704_FIRE")

        seq_html = '<a href="a_-00120.jpg">1</a><a href="a_+00060.jpg">2</a>'
        frames = parse_figlib_sequence_frames(seq_html, "20190704_FIRE", seqs[0]["url"])
        self.assertEqual([f["has_smoke"] for f in frames], [0, 1])

        noon_ict = datetime(2025, 3, 15, 5, 0, tzinfo=timezone.utc)  # 12:00 ICT
        midnight_ict = datetime(2025, 3, 15, 17, 0, tzinfo=timezone.utc)  # 00:00 ICT
        self.assertGreater(estimate_solar_elevation_deg(16.0, 106.0, noon_ict), 50.0)
        self.assertLess(estimate_solar_elevation_deg(16.0, 106.0, midnight_ict), -40.0)

        with tempfile.TemporaryDirectory() as tmp:
            info = prepare_fasdd_dataset(out_dir=Path(tmp))
            self.assertTrue(Path(info["yolo_yaml"]).is_file())

    def test_model4_three_condition_cross_verified_labels(self) -> None:
        neg_src = CONFIRMED_NEGATIVE_SOURCES[0]
        # Tạo 4 pixel: 1 ngay tâm nhà máy công nghiệp, 3 trong các ô kiểm thử khác nhau
        pixels = pd.DataFrame(
            [
                {"grid_id": "VN_025_1200_10700", "date": "2024-03-02", "lat": 12.10, "lon": 107.10, "frp_mw": 25.0, "in_vietnam": True},
                {"grid_id": "VN_025_1225_10700", "date": "2024-03-02", "lat": 12.30, "lon": 107.10, "frp_mw": 15.0, "in_vietnam": True},
                {"grid_id": "VN_025_1000_10550", "date": "2024-03-02", "lat": 10.10, "lon": 105.60, "frp_mw": 10.0, "in_vietnam": True},
                {"grid_id": "VN_025_1525_10875", "date": "2024-03-02", "lat": neg_src["lat"], "lon": neg_src["lon"], "frp_mw": 50.0, "in_vietnam": True},
            ]
        )
        flagged = flag_confirmed_negative_pixels(pixels)
        self.assertTrue(bool(flagged.iloc[3]["is_negative_source"]))
        thermal_agg = aggregate_clean_thermal_pixels(pixels)

        forest_mask = pd.DataFrame(
            [
                {"grid_id": "VN_025_1200_10700", "forest_mask_ratio": 0.65, "model_version": "m1"},  # >= 20% + dry
                {"grid_id": "VN_025_1225_10700", "forest_mask_ratio": 0.65, "model_version": "m1"},  # >= 20% + wet + smoke
                {"grid_id": "VN_025_1000_10550", "forest_mask_ratio": 0.05, "model_version": "m1"},  # < 20% (ruộng lúa)
                {"grid_id": "VN_025_1525_10875", "forest_mask_ratio": 0.50, "model_version": "m1"},  # nguồn công nghiệp
            ]
        )
        dataset = pd.DataFrame(
            [
                {"grid_id": "VN_025_1200_10700", "date": "2024-03-01", "ffmc": 84.0, "tree_cover_mean": 65.0, "label": 1.0, "n_satellites": 2},
                {"grid_id": "VN_025_1225_10700", "date": "2024-03-01", "ffmc": 60.0, "tree_cover_mean": 65.0, "label": 1.0, "n_satellites": 2},
                {"grid_id": "VN_025_1000_10550", "date": "2024-03-01", "ffmc": 86.0, "tree_cover_mean": 5.0, "label": 1.0, "n_satellites": 2},
                {"grid_id": "VN_025_1525_10875", "date": "2024-03-01", "ffmc": 85.0, "tree_cover_mean": 50.0, "label": 1.0, "n_satellites": 2},
                {"grid_id": "VN_025_1200_10700", "date": "2024-03-02", "ffmc": 85.0, "tree_cover_mean": 65.0, "label": np.nan, "n_satellites": 1},
            ]
        )
        smoke_daily = pd.DataFrame(
            [{"grid_id": "VN_025_1225_10700", "issue_date": "2024-03-02", "smoke_prob": 0.88}]
        )

        cleaned, summary = apply_three_condition_verification(
            dataset_df=dataset,
            forest_mask_df=forest_mask,
            thermal_agg_df=thermal_agg,
            smoke_daily_df=smoke_daily,
        )
        by_key = {(r["grid_id"], r["issue_date"]): r for _, r in cleaned.iterrows()}
        self.assertEqual(by_key[("VN_025_1200_10700", "2024-03-01")]["label_clean"], 1.0)
        self.assertEqual(by_key[("VN_025_1200_10700", "2024-03-01")]["label_verification_tier"], "tier2_cross_verified_ffmc_and_forest")
        self.assertEqual(by_key[("VN_025_1225_10700", "2024-03-01")]["label_clean"], 1.0)
        self.assertEqual(by_key[("VN_025_1225_10700", "2024-03-01")]["label_verification_tier"], "tier1_cross_verified_smoke_and_forest")
        self.assertEqual(by_key[("VN_025_1000_10550", "2024-03-01")]["label_clean"], 0.0)
        self.assertEqual(by_key[("VN_025_1000_10550", "2024-03-01")]["label_verification_tier"], "rejected_low_forest_mask")
        self.assertEqual(by_key[("VN_025_1525_10875", "2024-03-01")]["label_clean"], 0.0)
        self.assertEqual(by_key[("VN_025_1525_10875", "2024-03-01")]["label_verification_tier"], "rejected_negative_source")
        self.assertTrue(pd.isna(by_key[("VN_025_1200_10700", "2024-03-02")]["label_clean"]))
        self.assertEqual(summary["clean_positive_count"], 2)


if __name__ == "__main__":
    unittest.main()
