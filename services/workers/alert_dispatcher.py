"""services/workers/alert_dispatcher.py
------------------------------------
Alerting Engine đa kênh (Telegram Bot API, Webhook JSON chuẩn Zalo OA, SMTP Email)
tích hợp kiểm tra giao cắt không gian (`ST_Intersects` / Shapely) & cơ chế Cooldown 60 phút.
"""

from __future__ import annotations

import json
import smtplib
from email.message import EmailMessage
from typing import Any, Callable, Dict, List, Optional

import requests

from services.api.core.config import get_api_settings
from services.api.core.database import session_scope
from services.api.repositories.saas_repository import (
    create_alert_log,
    find_assets_intersecting_point,
    is_asset_in_cooldown,
)


def _send_telegram(bot_token: str, chat_id: str, text: str) -> None:
    if not bot_token:
        return  # Bỏ qua gửi HTTP thật nếu chưa cấu hình bot token (dev/test)
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    resp = requests.post(url, json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"}, timeout=10)
    resp.raise_for_status()


def _send_webhook(webhook_url: str, payload: Dict[str, Any]) -> None:
    resp = requests.post(webhook_url, json=payload, timeout=10)
    resp.raise_for_status()


def _send_email(smtp_host: str, smtp_port: int, smtp_user: str, smtp_password: str, smtp_from: str, to_addr: str, subject: str, body: str) -> None:
    if not smtp_host:
        return  # Dev/test mode không có SMTP server
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_from
    msg["To"] = to_addr
    msg.set_content(body)
    with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
        if smtp_user:
            server.starttls()
            server.login(smtp_user, smtp_password)
        server.send_message(msg)


def build_zalo_ready_payload(
    asset_name: str,
    province: str,
    severity: str,
    hotspot: Dict[str, Any],
) -> Dict[str, Any]:
    """Tạo JSON payload chuẩn hóa sẵn sàng tích hợp Zalo OA / Webhook doanh nghiệp."""
    return {
        "event": "WILDFIRE_ALERT",
        "severity": severity,
        "asset_name": asset_name,
        "province": province,
        "hotspot": {
            "id": hotspot.get("id"),
            "source": hotspot.get("source"),
            "slot_utc": hotspot.get("slot_utc"),
            "lat": hotspot.get("lat"),
            "lon": hotspot.get("lon"),
            "grid_id": hotspot.get("grid_id"),
            "frp_mw": hotspot.get("frp_mw"),
            "persistence_count": hotspot.get("persistence_count", 1),
            "status": hotspot.get("status", "single_frame"),
        },
        "zalo_oa_template": {
            "title": f"[{severity}] Cảnh báo dị nhiệt gần {asset_name}",
            "message": (
                f"Phát hiện điểm nhiệt {hotspot.get('source')} tại ({hotspot.get('lat')}, {hotspot.get('lon')}), "
                f"FRP={hotspot.get('frp_mw')} MW, xác thực {hotspot.get('persistence_count', 1)} khung hình."
            ),
        },
    }


def dispatch_hotspot_event(
    hotspot: Dict[str, Any],
    *,
    webhook_sender: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    telegram_sender: Optional[Callable[[str, str, str], None]] = None,
    email_sender: Optional[Callable[[str, str, str], None]] = None,
) -> Dict[str, Any]:
    """Giao cắt điểm dị nhiệt với vùng tài sản khách hàng và gửi cảnh báo đa kênh kèm Cooldown 60 phút."""
    if hotspot.get("is_industrial_noise"):
        return {"status": "ignored_noise", "dispatched": 0, "cooldown_skipped": 0, "alerts": []}

    settings = get_api_settings()
    lat = float(hotspot["lat"])
    lon = float(hotspot["lon"])
    persistence = int(hotspot.get("persistence_count", 1))
    frp = float(hotspot.get("frp_mw", 0.0))
    severity = "CRITICAL" if (persistence >= 2 or frp >= 25.0) else "HIGH"

    send_wh = webhook_sender or _send_webhook
    send_tg = telegram_sender or (lambda cid, txt: _send_telegram(settings.telegram_bot_token, cid, txt))
    send_em = email_sender or (
        lambda to, subj, body: _send_email(
            settings.smtp_host, settings.smtp_port, settings.smtp_user,
            settings.smtp_password, settings.smtp_from, to, subj, body,
        )
    )

    dispatched_logs: List[Dict[str, Any]] = []
    cooldown_skipped = 0

    with session_scope() as db:
        matched_assets = find_assets_intersecting_point(db, lat=lat, lon=lon, buffer_deg=0.15)
        for asset in matched_assets:
            if is_asset_in_cooldown(db, asset.id, cooldown_minutes=settings.alert_cooldown_minutes):
                cooldown_skipped += 1
                create_alert_log(
                    db,
                    org_id=asset.org_id,
                    asset_id=asset.id,
                    hotspot_id=hotspot.get("id"),
                    severity=severity,
                    channel="system",
                    recipient="cooldown_guard",
                    payload={"reason": f"Cooldown {settings.alert_cooldown_minutes}m active"},
                    status="cooldown_skipped",
                )
                continue

            channels = json.loads(asset.alert_channels_json or "{}")
            payload = build_zalo_ready_payload(asset.name, asset.province, severity, hotspot)
            msg_text = payload["zalo_oa_template"]["message"]

            tg_id = str(channels.get("telegram_chat_id") or "").strip()
            wh_url = str(channels.get("webhook_url") or "").strip()
            email_addr = str(channels.get("email") or "").strip()

            targets: List[tuple[str, str]] = []
            if tg_id:
                targets.append(("telegram", tg_id))
            if wh_url:
                targets.append(("webhook", wh_url))
            if email_addr:
                targets.append(("email", email_addr))
            if not targets:
                targets.append(("webhook", "internal_audit_log"))

            for ch, rcpt in targets:
                st = "sent"
                try:
                    if ch == "telegram":
                        send_tg(rcpt, f"<b>{payload['zalo_oa_template']['title']}</b>\n{msg_text}")
                    elif ch == "webhook" and rcpt != "internal_audit_log":
                        send_wh(rcpt, payload)
                    elif ch == "email":
                        send_em(rcpt, payload["zalo_oa_template"]["title"], msg_text)
                except Exception as exc:
                    st = "failed"
                    payload["error"] = str(exc)

                log_row = create_alert_log(
                    db,
                    org_id=asset.org_id,
                    asset_id=asset.id,
                    hotspot_id=hotspot.get("id"),
                    severity=severity,
                    channel=ch,
                    recipient=rcpt,
                    payload=payload,
                    status=st,
                )
                dispatched_logs.append({"id": log_row.id, "asset_id": asset.id, "channel": ch, "status": st})

    return {
        "status": "processed",
        "matched_assets": len(matched_assets) if "matched_assets" in locals() else 0,
        "dispatched": len([x for x in dispatched_logs if x["status"] == "sent"]),
        "cooldown_skipped": cooldown_skipped,
        "alerts": dispatched_logs,
    }


def dispatch_alerts(alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tương thích ngược giao diện tổng hợp hàng loạt."""
    total_sent = 0
    for item in alerts:
        res = dispatch_hotspot_event(item)
        total_sent += int(res.get("dispatched", 0))
    return {"status": "ok", "total_checked": len(alerts), "dispatched": total_sent}
