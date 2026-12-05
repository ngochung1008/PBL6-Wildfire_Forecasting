"""services/api/repositories/saas_repository.py
----------------------------------------------
Lớp truy cập dữ liệu SaaS (Organizations, Users, MonitoredAssets, RealtimeHotspots, AlertLogs).
Hỗ trợ đồng thời PostGIS (`ST_Intersects`) trên PostgreSQL và Shapely fallback trên SQLite.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from pyproj import Geod
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from services.api.models.db_models import AlertLog, FireHotspotRealtime, MonitoredAsset

_WGS84_GEOD = Geod(ellps="WGS84")


def _extract_geometries(geojson_obj: Dict[str, Any]) -> List[Any]:
    gtype = geojson_obj.get("type")
    if gtype == "FeatureCollection":
        return [shape(f["geometry"]) for f in geojson_obj.get("features", []) if f.get("geometry")]
    if gtype == "Feature":
        return [shape(geojson_obj["geometry"])] if geojson_obj.get("geometry") else []
    if gtype:
        return [shape(geojson_obj)]
    raise ValueError("GeoJSON không hợp lệ: thiếu trường 'type'.")


def normalize_asset_geometry(geojson_obj: Dict[str, Any]) -> Tuple[str, float, Dict[str, Any]]:
    """Chuẩn hóa GeoJSON (Polygon/MultiPolygon/LineString) -> (MultiPolygon WKT, area_ha, normalized_geojson)."""
    geoms = _extract_geometries(geojson_obj)
    if not geoms:
        raise ValueError("GeoJSON không chứa đối tượng hình học nào.")

    polys: List[Polygon] = []
    for g in geoms:
        if g.is_empty:
            continue
        if g.geom_type in ("LineString", "MultiLineString", "Point", "MultiPoint"):
            g = g.buffer(0.01)  # Đệm ~1.1km cho hành lang lưới điện / điểm giám sát
        if g.geom_type == "Polygon":
            polys.append(g)
        elif g.geom_type == "MultiPolygon":
            polys.extend(list(g.geoms))
        elif g.geom_type == "GeometryCollection":
            for sub in g.geoms:
                if sub.geom_type == "Polygon":
                    polys.append(sub)
                elif sub.geom_type == "MultiPolygon":
                    polys.extend(list(sub.geoms))

    if not polys:
        raise ValueError("Không thể chuyển đổi hình học sang vùng đa giác hợp lệ.")

    merged = unary_union(polys)
    mp = MultiPolygon([merged]) if merged.geom_type == "Polygon" else merged
    area_m2, _ = _WGS84_GEOD.geometry_area_perimeter(mp)
    area_ha = round(abs(float(area_m2)) / 10000.0, 2)
    return mp.wkt, area_ha, mapping(mp)


def create_monitored_asset(
    db: Session,
    *,
    org_id: int,
    name: str,
    geojson_obj: Dict[str, Any],
    asset_type: str = "forest",
    province: str = "Việt Nam",
    ecoregion: str = "other",
    alert_threshold: float = 0.21,
    alert_channels: Optional[Dict[str, Any]] = None,
) -> MonitoredAsset:
    wkt, area_ha, norm_gj = normalize_asset_geometry(geojson_obj)
    asset = MonitoredAsset(
        org_id=org_id,
        name=name,
        asset_type=asset_type,
        geom=wkt,
        geojson_raw=json.dumps(norm_gj, ensure_ascii=False),
        area_ha=area_ha,
        province=province,
        ecoregion=ecoregion,
        alert_threshold=float(alert_threshold),
        alert_channels_json=json.dumps(alert_channels or {}, ensure_ascii=False),
        is_active=True,
    )
    db.add(asset)
    db.commit()
    db.refresh(asset)
    return asset


def list_monitored_assets(db: Session, org_id: Optional[int] = None) -> List[MonitoredAsset]:
    stmt = select(MonitoredAsset).where(MonitoredAsset.is_active.is_(True))
    if org_id is not None:
        stmt = stmt.where(MonitoredAsset.org_id == org_id)
    stmt = stmt.order_by(desc(MonitoredAsset.created_at), desc(MonitoredAsset.id))
    return list(db.scalars(stmt).all())


def get_monitored_asset(db: Session, asset_id: int, org_id: Optional[int] = None) -> Optional[MonitoredAsset]:
    stmt = select(MonitoredAsset).where(MonitoredAsset.id == asset_id, MonitoredAsset.is_active.is_(True))
    if org_id is not None:
        stmt = stmt.where(MonitoredAsset.org_id == org_id)
    return db.scalar(stmt)


def update_asset_channels(
    db: Session,
    asset: MonitoredAsset,
    *,
    alert_threshold: Optional[float] = None,
    alert_channels: Optional[Dict[str, Any]] = None,
) -> MonitoredAsset:
    if alert_threshold is not None:
        asset.alert_threshold = float(alert_threshold)
    if alert_channels is not None:
        existing = json.loads(asset.alert_channels_json or "{}")
        existing.update({k: v for k, v in alert_channels.items() if v is not None})
        asset.alert_channels_json = json.dumps(existing, ensure_ascii=False)
    db.add(asset)
    db.commit()
    db.refresh(asset)
    return asset


def soft_delete_asset(db: Session, asset: MonitoredAsset) -> None:
    asset.is_active = False
    db.add(asset)
    db.commit()


def find_assets_intersecting_point(db: Session, lat: float, lon: float, buffer_deg: float = 0.05) -> List[MonitoredAsset]:
    """Tìm các tài sản bị giao cắt hoặc nằm trong vùng đệm điểm dị nhiệt."""
    dialect = db.bind.dialect.name if db.bind is not None else "sqlite"
    if dialect == "postgresql":
        try:
            point_expr = func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326)
            stmt = select(MonitoredAsset).where(
                MonitoredAsset.is_active.is_(True),
                func.ST_DWithin(MonitoredAsset.geom, point_expr, buffer_deg),
            )
            return list(db.scalars(stmt).all())
        except Exception:
            pass

    pt = Point(lon, lat)
    matched: List[MonitoredAsset] = []
    for asset in list_monitored_assets(db):
        try:
            poly = shape(json.loads(asset.geojson_raw))
            if poly.buffer(buffer_deg).intersects(pt):
                matched.append(asset)
        except Exception:
            continue
    return matched


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def upsert_realtime_hotspots(
    db: Session,
    records: List[Dict[str, Any]],
    lookback_minutes: int = 45,
) -> List[FireHotspotRealtime]:
    """Lưu điểm dị nhiệt 10 phút kèm tính toán Temporal Persistence & trạng thái lọc nhiễu."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=lookback_minutes)
    recent_rows = list(
        db.scalars(
            select(FireHotspotRealtime).where(FireHotspotRealtime.created_at >= cutoff)
        ).all()
    )

    saved: List[FireHotspotRealtime] = []
    for rec in records:
        lat = float(rec["lat"])
        lon = float(rec["lon"])
        is_noise = bool(rec.get("is_industrial_noise", False))

        # Đếm số khung hình trước đó cùng tọa độ (< 5km) trong cửa sổ 45 phút
        prior_matches = [
            r for r in recent_rows
            if _haversine_km(lat, lon, r.lat, r.lon) <= 5.0
        ]
        persistence = int(rec.get("persistence_count") or (len(prior_matches) + 1))

        if is_noise:
            status = "filtered_noise"
        elif persistence >= 2:
            status = "verified_multi_frame"
        else:
            status = "single_frame"

        row = FireHotspotRealtime(
            source=str(rec.get("source", "HIMAWARI9_IR")),
            slot_utc=str(rec.get("slot_utc", "")),
            lat=lat,
            lon=lon,
            geom=f"POINT({lon} {lat})",
            grid_id=str(rec.get("grid_id", "")),
            brightness_k=float(rec.get("brightness_k", 0.0)),
            frp_mw=float(rec.get("frp_mw", 0.0)),
            confidence=str(rec.get("confidence", "nominal")),
            persistence_count=persistence,
            is_industrial_noise=is_noise,
            noise_source_id=rec.get("noise_source_id"),
            status=status,
        )
        db.add(row)
        recent_rows.append(row)
        saved.append(row)

    db.commit()
    for row in saved:
        db.refresh(row)
    return saved


def list_realtime_hotspots(
    db: Session,
    *,
    limit: int = 200,
    include_noise: bool = True,
) -> List[FireHotspotRealtime]:
    stmt = select(FireHotspotRealtime)
    if not include_noise:
        stmt = stmt.where(FireHotspotRealtime.is_industrial_noise.is_(False))
    stmt = stmt.order_by(desc(FireHotspotRealtime.created_at), desc(FireHotspotRealtime.id)).limit(limit)
    return list(db.scalars(stmt).all())


def is_asset_in_cooldown(db: Session, asset_id: int, cooldown_minutes: int = 60) -> bool:
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=cooldown_minutes)
    recent = db.scalar(
        select(AlertLog)
        .where(
            AlertLog.asset_id == asset_id,
            AlertLog.status.in_(["sent", "acknowledged"]),
            AlertLog.created_at >= cutoff,
        )
        .limit(1)
    )
    return recent is not None


def create_alert_log(
    db: Session,
    *,
    org_id: int,
    asset_id: int,
    hotspot_id: Optional[int],
    severity: str,
    channel: str,
    recipient: str,
    payload: Dict[str, Any],
    status: str = "sent",
) -> AlertLog:
    row = AlertLog(
        org_id=org_id,
        asset_id=asset_id,
        hotspot_id=hotspot_id,
        severity=severity,
        channel=channel,
        recipient=recipient,
        payload_json=json.dumps(payload, ensure_ascii=False),
        status=status,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def list_alert_logs(db: Session, org_id: Optional[int] = None, limit: int = 100) -> List[AlertLog]:
    stmt = select(AlertLog)
    if org_id is not None:
        stmt = stmt.where(AlertLog.org_id == org_id)
    stmt = stmt.order_by(desc(AlertLog.created_at), desc(AlertLog.id)).limit(limit)
    return list(db.scalars(stmt).all())


def acknowledge_alert_log(db: Session, alert_id: int, user_id: int, org_id: Optional[int] = None) -> Optional[AlertLog]:
    stmt = select(AlertLog).where(AlertLog.id == alert_id)
    if org_id is not None:
        stmt = stmt.where(AlertLog.org_id == org_id)
    row = db.scalar(stmt)
    if row is None:
        return None
    row.status = "acknowledged"
    row.acknowledged_by = user_id
    row.acknowledged_at = datetime.now(timezone.utc)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row
