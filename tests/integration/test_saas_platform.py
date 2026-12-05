"""tests/integration/test_saas_platform.py
-------------------------------------------
Kiểm thử End-to-End nền tảng SaaS B2B:
1. Đăng ký tổ chức & người dùng -> Đăng nhập JWT -> Cấp X-API-Key.
2. Tạo MonitoredAsset GeoJSON -> Cấu hình kênh Telegram & Webhook.
3. Giả lập chuỗi dị nhiệt 10 phút (`ingest_10m_worker`):
   - Lọc nhiễu công nghiệp (`NEG_02_BIM_SON_CEMENT`).
   - Xác thực đa khung hình (`persistence_count >= 2`) & Pub/Sub.
4. Kích hoạt `alert_dispatcher` (mock Telegram & Webhook) + Kiểm tra Cooldown 60 phút + Acknowledge alert.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from services.api.core.cache import CacheClient
from services.api.core.database import init_db, reset_engine_for_tests
from services.api.main import app
from services.workers.alert_dispatcher import dispatch_hotspot_event
from services.workers.ingest_10m_worker import HOTSPOT_PUBSUB_CHANNEL, process_hotspot_batch


class TestSaaSPlatformE2E(unittest.TestCase):
    """Kiểm chứng toàn bộ luồng SaaS: Auth -> Assets -> 10m Persistence -> Alerting."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        db_path = Path(cls._tmpdir.name) / "test_saas.db"
        reset_engine_for_tests(f"sqlite:///{db_path.as_posix()}")
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()
        init_db(seed_demo=True)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._client_cm.__exit__(None, None, None)
        reset_engine_for_tests(None)
        try:
            cls._tmpdir.cleanup()
        except OSError:
            pass

    def test_full_saas_auth_assets_nrt_and_alerting_flow(self) -> None:
        # 1. Đăng ký tổ chức mới & Đăng nhập JWT
        reg_resp = self.client.post(
            "/api/v1/auth/register",
            json={
                "email": "admin@lamnghiep-daklak.vn",
                "password": "StrongPassword!123",
                "full_name": "Nguyễn Văn A",
                "org_name": "Công ty Lâm nghiệp Đắk Lắk",
            },
        )
        self.assertEqual(reg_resp.status_code, 201)
        reg_data = reg_resp.json()
        self.assertIn("access_token", reg_data)

        login_resp = self.client.post(
            "/api/v1/auth/login",
            json={"email": "admin@lamnghiep-daklak.vn", "password": "StrongPassword!123"},
        )
        self.assertEqual(login_resp.status_code, 200)
        token = login_resp.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        me_resp = self.client.get("/api/v1/auth/me", headers=headers)
        self.assertEqual(me_resp.status_code, 200)
        self.assertFalse(me_resp.json()["demo_mode"])
        self.assertEqual(me_resp.json()["user"]["role"], "org_admin")

        # Cấp X-API-Key & xác thực bằng header X-API-Key
        key_resp = self.client.post("/api/v1/auth/api-keys", headers=headers)
        self.assertEqual(key_resp.status_code, 200)
        api_key = key_resp.json()["api_key"]
        me_key_resp = self.client.get("/api/v1/auth/me", headers={"X-API-Key": api_key})
        self.assertEqual(me_key_resp.status_code, 200)

        # 2. Tạo vùng tài sản GeoJSON & cấu hình kênh cảnh báo
        asset_resp = self.client.post(
            "/api/v1/assets",
            headers=headers,
            json={
                "name": "Lô rừng Ea Súp 102",
                "asset_type": "forest",
                "province": "Đắk Lắk",
                "ecoregion": "tay_nguyen",
                "alert_threshold": 0.20,
                "geojson": {
                    "type": "Polygon",
                    "coordinates": [[[107.6, 13.0], [108.0, 13.0], [108.0, 13.3], [107.6, 13.3], [107.6, 13.0]]],
                },
                "alert_channels": {
                    "telegram_chat_id": "-10099887766",
                    "webhook_url": "https://mock.enterprise.vn/hooks/wildfire",
                    "email": "trucban@lamnghiep-daklak.vn",
                },
            },
        )
        self.assertEqual(asset_resp.status_code, 201)
        asset = asset_resp.json()
        asset_id = asset["id"]
        self.assertGreater(asset["area_ha"], 10000.0)

        # Kiểm tra cập nhật kênh cảnh báo & tính rủi ro cho tài sản
        patch_resp = self.client.patch(
            f"/api/v1/assets/{asset_id}/channels",
            headers=headers,
            json={"alert_threshold": 0.18, "alert_channels": {"telegram_chat_id": "-10011223344"}},
        )
        self.assertEqual(patch_resp.status_code, 200)
        self.assertEqual(patch_resp.json()["alert_threshold"], 0.18)

        risk_resp = self.client.get(f"/api/v1/assets/{asset_id}/risk", headers=headers)
        self.assertEqual(risk_resp.status_code, 200)
        self.assertIn("forecast_risk", risk_resp.json())

        # 3. Giả lập ingest 10 phút: 1 điểm nhiễu công nghiệp (Bỉm Sơn) + 2 khung liên tiếp tại Lô rừng Ea Súp
        cache = CacheClient("redis://127.0.0.1:6399/0")  # tự động fallback in-memory
        published_events: list[dict] = []
        cache.subscribe_local(HOTSPOT_PUBSUB_CHANNEL, lambda ev: published_events.append(ev))

        batch1 = process_hotspot_batch(
            [
                {"source": "HIMAWARI9_IR", "slot_utc": "2026-11-19T14:10Z", "lat": 20.082, "lon": 105.865, "frp_mw": 45.0},
                {"source": "HIMAWARI9_IR", "slot_utc": "2026-11-19T14:10Z", "lat": 13.150, "lon": 107.800, "frp_mw": 18.5},
            ],
            cache=cache,
        )
        self.assertEqual(batch1["filtered_noise"], 1)
        self.assertEqual(batch1["published_events"], 1)

        # Khung hình thứ 2 sau 10 phút tại cùng tọa độ Ea Súp -> persistence_count == 2 -> verified_multi_frame
        batch2 = process_hotspot_batch(
            [
                {"source": "HIMAWARI9_IR", "slot_utc": "2026-11-19T14:20Z", "lat": 13.152, "lon": 107.802, "frp_mw": 31.2},
            ],
            cache=cache,
        )
        self.assertEqual(batch2["verified_multi_frame"], 1)
        verified_hs = batch2["hotspots"][0]
        self.assertEqual(verified_hs["persistence_count"], 2)
        self.assertEqual(verified_hs["status"], "verified_multi_frame")

        nrt_resp = self.client.get("/api/v1/hotspots/realtime", headers=headers)
        self.assertEqual(nrt_resp.status_code, 200)
        self.assertEqual(nrt_resp.json()["verified_count"], 1)
        self.assertEqual(nrt_resp.json()["filtered_noise_count"], 1)

        # 4. Kích hoạt Alert Dispatcher (mock Telegram & Webhook) & kiểm tra Cooldown 60 phút
        sent_webhooks: list[tuple[str, dict]] = []
        sent_telegrams: list[tuple[str, str]] = []

        res_alert_1 = dispatch_hotspot_event(
            verified_hs,
            webhook_sender=lambda url, pl: sent_webhooks.append((url, pl)),
            telegram_sender=lambda cid, txt: sent_telegrams.append((cid, txt)),
            email_sender=lambda to, subj, body: None,
        )
        self.assertGreaterEqual(res_alert_1["dispatched"], 2)
        self.assertEqual(len(sent_webhooks), 1)
        self.assertEqual(sent_telegrams[0][0], "-10011223344")
        self.assertEqual(sent_webhooks[0][1]["event"], "WILDFIRE_ALERT")

        # Gửi lại ngay lập tức -> phải bị Cooldown 60 phút chặn
        res_alert_2 = dispatch_hotspot_event(
            verified_hs,
            webhook_sender=lambda url, pl: sent_webhooks.append((url, pl)),
            telegram_sender=lambda cid, txt: sent_telegrams.append((cid, txt)),
        )
        self.assertEqual(res_alert_2["dispatched"], 0)
        self.assertGreaterEqual(res_alert_2["cooldown_skipped"], 1)

        # Kiểm tra danh sách alert_logs & xác nhận (ack) cảnh báo
        alerts_resp = self.client.get("/api/v1/alerts", headers=headers)
        self.assertEqual(alerts_resp.status_code, 200)
        alerts = alerts_resp.json()
        self.assertGreater(len(alerts), 0)
        ack_resp = self.client.post(f"/api/v1/alerts/{alerts[0]['id']}/ack", headers=headers)
        self.assertEqual(ack_resp.status_code, 200)
        self.assertEqual(ack_resp.json()["status"], "acknowledged")


if __name__ == "__main__":
    unittest.main()
