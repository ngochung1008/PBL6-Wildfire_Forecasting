"""tests/integration/test_api_forecast.py
------------------------------------------
Kiểm thử tích hợp End-to-End cho FastAPI Backend trên hệ quy chiếu chuẩn Quốc gia `0.10°` (2.793 ô):
- Lifespan + SHA-256 verification cho bộ mô hình lai (Temporal DL + GBDT + Thermal + Conformal Meta-Fusion).
- Dự báo lịch sử & Thời gian thực (`live=true`, TTL 30m, `last_updated_utc`).
- Giải thích TreeSHAP Top 4 trên đủ 87 đặc trưng & soi chi tiết lưới con `0.025°` (~2.7 km, 16 ô con).
"""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from services.api.main import app


class TestWildfireForecastAPI(unittest.TestCase):
    """Kiểm chứng khởi động Lifespan, nạp Multi-Modal 0.10° bundle và toàn bộ REST endpoints."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)

    def test_system_health_and_audit(self) -> None:
        health_resp = self.client.get("/api/v1/system/health")
        self.assertEqual(health_resp.status_code, 200)
        health = health_resp.json()
        self.assertEqual(health["status"], "healthy")
        self.assertTrue(health["model_verified"])
        self.assertFalse(health["smoke_model_enabled"])
        self.assertEqual(health["n_cells"], 2793)
        self.assertIn("watch", health["thresholds"])
        self.assertIn("max_f1", health["operational_modes"])

        audit_resp = self.client.get("/api/v1/system/audit")
        self.assertEqual(audit_resp.status_code, 200)
        audit = audit_resp.json()
        self.assertEqual(audit["model_version"], health["model_version"])
        self.assertIn("weather_risk", audit["models_telemetry"])
        self.assertIn("comparison_test_2025", audit["evaluation_report"])
        self.assertIn("grid010_full_report", audit["evaluation_report"])

    def test_daily_forecast_conformal_treeshap_and_subgrid_0025(self) -> None:
        daily_resp = self.client.get("/api/v1/forecast/daily?date=2026-04-15")
        self.assertEqual(daily_resp.status_code, 200)
        daily = daily_resp.json()
        self.assertEqual(len(daily["cells"]), 2793)
        self.assertEqual(len(daily["top_hotspots"]), 15)
        self.assertFalse(daily["is_live"])

        sample_cell = daily["top_hotspots"][0]
        self.assertTrue(sample_cell["grid_id"].startswith("VN_010_"))
        self.assertIn("modality_scores", sample_cell)
        self.assertEqual(sample_cell["modality_scores"]["smoke_det"], 0.0)
        self.assertIn("modality_attribution", sample_cell)
        self.assertIn(sample_cell["confidence_level"], {"HIGH", "MEDIUM", "LOW"})
        self.assertTrue(0.0 <= float(sample_cell["uncertainty_score"]) <= 1.0)
        self.assertIn("dl_temporal_risk", sample_cell)
        self.assertIn("cams_pm25", sample_cell)
        self.assertIn("cams_aod", sample_cell)
        self.assertIn("forest_edge_road_density", sample_cell)

        gid = sample_cell["grid_id"]
        detail_resp = self.client.get(f"/api/v1/forecast/cell/{gid}?date=2026-04-15")
        self.assertEqual(detail_resp.status_code, 200)
        detail = detail_resp.json()
        self.assertEqual(detail["cell"]["grid_id"], gid)
        self.assertEqual(len(detail["xai_top_drivers"]), 4)
        self.assertGreater(len(detail["weather_history_14d"]), 0)

        subgrid_resp = self.client.get(f"/api/v1/forecast/cell/{gid}/subgrid?date=2026-04-15")
        self.assertEqual(subgrid_resp.status_code, 200)
        subgrid = subgrid_resp.json()
        self.assertEqual(subgrid["parent_grid_id"], gid)
        self.assertEqual(subgrid["subgrid_resolution_deg"], 0.025)
        self.assertEqual(len(subgrid["subcells"]), 16)
        self.assertTrue(all(0.0 <= s["local_probability"] <= 1.0 for s in subgrid["subcells"]))

    def test_live_mode_and_metrics_summary(self) -> None:
        live_resp = self.client.get("/api/v1/forecast/daily?live=true")
        self.assertEqual(live_resp.status_code, 200)
        live_data = live_resp.json()
        self.assertTrue(live_data["is_live"])
        self.assertTrue(bool(live_data.get("last_updated_utc")))
        self.assertEqual(len(live_data["cells"]), 2793)

        m_resp = self.client.get("/api/v1/metrics/summary")
        self.assertEqual(m_resp.status_code, 200)
        m_data = m_resp.json()
        self.assertEqual(m_data["n_cells"], 2793)
        self.assertIn("fusion_010", m_data)
        self.assertIn("grid010_report", m_data)

        bt_resp = self.client.get("/api/v1/backtest/real-fires")
        self.assertEqual(bt_resp.status_code, 200)
        bt_data = bt_resp.json()
        self.assertGreater(len(bt_data["events"]), 0)
        self.assertTrue(bt_data["events"][0]["grid_id"].startswith("VN_010_"))

    def test_asset_intersect_geojson(self) -> None:
        payload = {
            "asset_name": "Rừng phòng hộ Tây Nguyên Test",
            "geojson": {
                "type": "Polygon",
                "coordinates": [[[107.8, 12.5], [108.3, 12.5], [108.3, 13.0], [107.8, 13.0], [107.8, 12.5]]],
            },
        }
        resp = self.client.post("/api/v1/assets/intersect", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreater(data["core_cell_count"], 0)
        self.assertIn(data["highest_risk_tier"], {"LOW", "WATCH", "HIGH", "CRITICAL"})


if __name__ == "__main__":
    unittest.main()
