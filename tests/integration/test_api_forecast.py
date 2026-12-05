"""tests/integration/test_api_forecast.py
------------------------------------------
Kiểm thử tích hợp End-to-End cho FastAPI Backend (Lifespan + Multi-Modal Inference + GeoJSON).
"""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from services.api.main import app


class TestWildfireForecastAPI(unittest.TestCase):
    """Kiểm chứng khởi động Lifespan, nạp Multi-Modal bundle và toàn bộ REST endpoints."""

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
        self.assertEqual(health["n_cells"], 460)
        self.assertIn("watch", health["thresholds"])
        self.assertIn("max_f1", health["operational_modes"])

        audit_resp = self.client.get("/api/v1/system/audit")
        self.assertEqual(audit_resp.status_code, 200)
        audit = audit_resp.json()
        self.assertEqual(audit["model_version"], health["model_version"])
        self.assertIn("weather_risk", audit["models_telemetry"])
        self.assertIn("comparison_test_2025", audit["evaluation_report"])

    def test_daily_forecast_and_cell_detail_treeshap(self) -> None:
        daily_resp = self.client.get("/api/v1/forecast/daily")
        self.assertEqual(daily_resp.status_code, 200)
        daily = daily_resp.json()
        self.assertEqual(len(daily["cells"]), 460)
        self.assertEqual(len(daily["top_hotspots"]), 15)

        sample_cell = daily["top_hotspots"][0]
        self.assertIn("modality_scores", sample_cell)
        self.assertEqual(sample_cell["modality_scores"]["smoke_det"], 0.0)
        self.assertIn("modality_attribution", sample_cell)

        gid = sample_cell["grid_id"]
        detail_resp = self.client.get(f"/api/v1/forecast/cell/{gid}")
        self.assertEqual(detail_resp.status_code, 200)
        detail = detail_resp.json()
        self.assertEqual(detail["cell"]["grid_id"], gid)
        self.assertGreater(len(detail["xai_top_drivers"]), 0)
        self.assertLessEqual(len(detail["xai_top_drivers"]), 4)
        self.assertGreater(len(detail["weather_history_14d"]), 0)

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
