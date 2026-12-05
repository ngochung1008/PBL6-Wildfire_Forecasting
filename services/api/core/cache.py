"""services/api/core/cache.py
--------------------------
Lớp Redis Cache & Pub/Sub kèm cơ chế fallback in-memory tự động
khi không có Redis server (phục vụ local dev & test suite).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.api.core.config import get_api_settings


class CacheClient:
    """Wrapper Redis hỗ trợ JSON cache với TTL và Pub/Sub fallback in-memory."""

    def __init__(self, redis_url: str) -> None:
        self._redis_url = redis_url
        self._lock = threading.Lock()
        self._mem_store: Dict[str, Tuple[str, float]] = {}
        self._subscribers: Dict[str, List[Callable[[Dict[str, Any]], None]]] = {}
        self._redis: Any = None
        self.backend_mode: str = "memory"
        self._connect()

    def _connect(self) -> None:
        try:
            import redis

            client = redis.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
            )
            client.ping()
            self._redis = client
            self.backend_mode = "redis"
        except Exception:
            self._redis = None
            self.backend_mode = "memory"

    def get_json(self, key: str) -> Optional[Any]:
        if self._redis is not None:
            try:
                raw = self._redis.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                pass
        with self._lock:
            entry = self._mem_store.get(key)
            if not entry:
                return None
            payload, expires_at = entry
            if expires_at > 0 and time.time() > expires_at:
                self._mem_store.pop(key, None)
                return None
            return json.loads(payload)

    def set_json(self, key: str, value: Any, ttl_seconds: int = 3600) -> None:
        serialized = json.dumps(value, ensure_ascii=False)
        if self._redis is not None:
            try:
                self._redis.setex(key, ttl_seconds, serialized)
                return
            except Exception:
                pass
        with self._lock:
            expires_at = (time.time() + ttl_seconds) if ttl_seconds > 0 else 0.0
            self._mem_store[key] = (serialized, expires_at)

    def subscribe_local(self, channel: str, handler: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            self._subscribers.setdefault(channel, []).append(handler)

    def publish(self, channel: str, event: Dict[str, Any]) -> int:
        delivered = 0
        serialized = json.dumps(event, ensure_ascii=False)
        if self._redis is not None:
            try:
                delivered = int(self._redis.publish(channel, serialized))
            except Exception:
                pass
        with self._lock:
            handlers = list(self._subscribers.get(channel, []))
        for fn in handlers:
            fn(event)
            delivered += 1
        return delivered


_CACHE_LOCK = threading.Lock()
_CACHE_INSTANCE: Optional[CacheClient] = None


def get_cache_client() -> CacheClient:
    global _CACHE_INSTANCE
    with _CACHE_LOCK:
        if _CACHE_INSTANCE is None:
            settings = get_api_settings()
            _CACHE_INSTANCE = CacheClient(settings.redis_url)
        return _CACHE_INSTANCE
