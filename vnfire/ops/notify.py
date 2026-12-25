"""Gửi cảnh báo vận hành (job hỏng, bản tin trễ, sắp hết định mức) ra ngoài để người trực biết ngay.

Bật bằng biến môi trường (không đặt = chỉ ghi log, không gửi):
* ``VNFIRE_ALERT_WEBHOOK``: URL webhook nhận JSON ``{"text": ...}`` (Slack, Google Chat, Mattermost, Discord ``/slack``).
* ``VNFIRE_TELEGRAM_BOT_TOKEN`` + ``VNFIRE_TELEGRAM_CHAT_ID``: gửi qua bot Telegram.

Trên Modal: ``modal secret create vnfire-alerts VNFIRE_ALERT_WEBHOOK=...`` rồi deploy với
``VNFIRE_SECRETS=cds-api,vnfire-alerts``. Trên máy local: đặt trong ``.env`` hoặc biến môi trường của Windows.
Không bao giờ ném lỗi: cảnh báo hỏng không được làm hỏng job chính.
"""

from __future__ import annotations

import os

from vnfire.config import now_vn


def notify(text: str, level: str = "WARN") -> bool:
    msg = f"[VNFire v4 · {level} · {now_vn():%d/%m/%Y %H:%M} giờ VN] {text}"
    print(msg, flush=True)
    sent = False
    try:
        import requests

        hook = os.environ.get("VNFIRE_ALERT_WEBHOOK", "").strip()
        if hook:
            sent = requests.post(hook, json={"text": msg}, timeout=20).ok or sent
        tok = os.environ.get("VNFIRE_TELEGRAM_BOT_TOKEN", "").strip()
        chat = os.environ.get("VNFIRE_TELEGRAM_CHAT_ID", "").strip()
        if tok and chat:
            sent = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": msg},
                                 timeout=20).ok or sent
    except Exception as exc:  # noqa: BLE001
        print(f"[notify] failed: {exc}", flush=True)
    return sent
